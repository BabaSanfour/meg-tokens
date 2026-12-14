"""Whole-cortex regional power analyses: tonic baselines, feedback responses, and pre-press DT."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from coco_pipe.dim_reduction import (
    attach_cluster_p,
    cluster_p_adjust,
    grouped_p_adjust,
    project_basis,
    window_mask,
)
import numpy as np
import pandas as pd

from meg_tokens.analysis.lateralization import (
    cluster_rows,
    curve_table,
    fit_log_dt_slope,
    one_sample_table,
    pc_alignment_table,
    roi_columns,
    roi_means,
)
from meg_tokens.analysis.trials import join_stage1_token_times, nearest_samples
from meg_tokens.behavior.math.inference import (
    finite_mean,
    group_adjusted_mean,
    label_permutation_p,
    ols_beta,
    within_participant_ci95,
)
from meg_tokens.behavior.math.probability import decisive_token_index
from meg_tokens.behavior.schema import parse_token_directions
from meg_tokens.core import constants as const
from meg_tokens.io import index_by_name


def rois_360(sources: Sequence[str], *, frontal_theta: bool = False) -> dict[str, np.ndarray]:
    """Bilateral parcel positions of the planned cortical regions and the operculum control."""
    stems = [source.split("_")[1] for source in sources]
    frontal = {"frontal_theta": const.FRONTAL_THETA_ROI_STEMS} if frontal_theta else {}
    return roi_columns(stems, {**frontal, **const.REGIONAL_ROI_STEMS})


def _region_roi_groups(sources: Sequence[str]) -> list[str]:
    """Planned cortical region (or operculum control) of each parcel; empty for the others."""
    groups = {stem: name for name, stems in const.REGIONAL_ROI_STEMS.items() for stem in stems}
    return [groups.get(source.split("_")[1], "") for source in sources]


def _root_mean_square(traces: Sequence[np.ndarray], window: np.ndarray) -> np.ndarray:
    """Root mean square of each trace over ``window``: trials x traces."""
    return np.column_stack([np.sqrt(finite_mean(tr[:, window] ** 2, axis=1)) for tr in traces])


def regional_effect_tables(
    by_band: Mapping[str, Mapping[str, np.ndarray]],
    region_times: np.ndarray,
    roi_times: np.ndarray,
    window_s: tuple[float, float],
    prefix: Mapping[str, Any],
    mean_col: str,
    sources: Sequence[str],
    rois: Sequence[str],
    adj_360: Any,
    seed_seq: np.random.SeedSequence,
    n_jobs: int,
) -> dict[str, pd.DataFrame]:
    """Group tables of one regional effect in every band.

    Each band holds participant effects: ``regions`` (participants x ``region_times`` x 360),
    ``rois`` (participants x ``roi_times`` x cortical regions), and their values over
    ``window_s``, ``region_window`` and ``roi_window``. Returns spatiotemporal ``clusters`` (BH
    across bands), window ``maps`` with each parcel's cluster p (BH over parcels within band),
    window ``rois`` (BH over bands and cortical regions) and ``roi_curves``.
    """
    cluster_list: list[dict[str, Any]] = []
    frames: dict[str, list[pd.DataFrame]] = defaultdict(list)
    window = {"window_start_s": window_s[0], "window_end_s": window_s[1]}
    for band, effect in by_band.items():
        head = {"band": band, **prefix}
        cluster_list += cluster_rows(
            effect["regions"],
            region_times,
            head,
            seed_seq,
            n_jobs,
            adjacency=adj_360,
            space_labels=sources,
        )
        regions = one_sample_table(
            effect["region_window"], sources, {**head, **window}, mean_col, "region_name"
        )
        frames["maps"].append(regions.assign(roi_group=_region_roi_groups(sources)))
        frames["rois"].append(
            one_sample_table(effect["roi_window"], rois, {**head, **window}, mean_col, "roi_group")
        )
        frames["roi_curves"] += [
            curve_table(effect["rois"][..., i], roi_times, {**head, "roi_group": roi}, mean_col)
            for i, roi in enumerate(rois)
        ]
    tables = {name: pd.concat(parts, ignore_index=True) for name, parts in frames.items()}
    clusters = pd.DataFrame(cluster_list).rename(columns={"mean_diff": mean_col})
    tables["clusters"] = cluster_p_adjust(clusters, ["band"])
    maps = grouped_p_adjust(tables["maps"], ["band"], q_col="q_fdr")
    tables["maps"] = attach_cluster_p(maps, tables["clusters"], "region_name", ["band"])
    tables["rois"] = grouped_p_adjust(tables["rois"], q_col="q_fdr")
    return tables


def _tonic_effects(
    values: np.ndarray,
    names: Sequence[Any],
    prefix: Mapping[str, Any],
    mean_col: str,
    name_col: str,
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    fast_first: np.ndarray,
    seed_seq: np.random.SeedSequence,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Participant Fast minus Slow run means of ``values``, and their group table."""
    diffs = np.stack([values[fast].mean(0) - values[slow].mean(0) for fast, slow in splits])
    table = one_sample_table(diffs, names, prefix, mean_col, name_col).drop(columns=["t", "p"])
    table["p_run_perm"] = label_permutation_p(
        values, splits, const.CLUSTER_N_PERMUTATIONS, seed_seq
    )
    adjusted = pd.DataFrame([group_adjusted_mean(diff, fast_first) for diff in diffs.T])
    return diffs, table.join(adjusted.drop(columns="n_subjects").add_prefix("order_adj_"))


def tonic_baseline_tables(
    run_baselines: Mapping[str, Any],
    components: Mapping[str, np.ndarray],
    sources_by_band: Mapping[str, Sequence[str]],
    replicated: Mapping[str, Sequence[int]],
    display_signs: Mapping[tuple[str, int], float],
    first_condition: Mapping[str, str],
    adj_360: Any,
    seed: int = const.TONIC_SEED,
    n_jobs: int = 1,
) -> dict[str, pd.DataFrame]:
    """Fast minus Slow of log10 baseline power per run, on parcels, cortical regions and PCs.

    The test shuffles the speed labels of the runs within each participant (``p_run_perm``,
    adjusted as ``q_fdr``). ``order_adj_*`` is the same difference adjusted for which speed
    the participant did first. BH runs within band for parcels and cortical regions, and over
    all bands for the components.
    """
    power = np.asarray(run_baselines["b_run_linear"], dtype=float)
    log_power = np.log10(np.where(power > 0, power, np.nan))
    subject, condition = (np.asarray(run_baselines[key]) for key in ("subject", "condition"))
    runs = {
        sub: tuple(
            np.flatnonzero((subject == sub) & (condition == c)) for c in const.TASK_CONDITIONS
        )
        for sub in dict.fromkeys(run_baselines["subject"])
    }
    runs = {sub: rows for sub, rows in runs.items() if all(r.size for r in rows)}
    splits = list(runs.values())
    fast_key = const.CONDITION_KEYS[const.FAST_CONDITION]
    fast_first = np.array([first_condition[sub] == fast_key for sub in runs])
    sources = list(run_baselines["sources"])
    rois, source_pos = rois_360(sources), index_by_name(sources)
    seed_seq = np.random.SeedSequence(seed)
    cluster_list: list[dict[str, Any]] = []
    frames: dict[str, list[pd.DataFrame]] = defaultdict(list)
    for band_i, band in enumerate(run_baselines["bands"]):
        head, values = {"band": band}, log_power[:, band_i]
        shared = (splits, fast_first, seed_seq)
        diffs, regions = _tonic_effects(
            values, sources, head, "mean_diff_log10", "region_name", *shared
        )
        frames["regions"].append(regions.assign(roi_group=_region_roi_groups(sources)))
        cluster_list += cluster_rows(
            diffs, None, head, seed_seq, n_jobs, adjacency=adj_360, space_labels=sources
        )
        roi_values = roi_means(values, rois)
        frames["rois"].append(
            _tonic_effects(roi_values, list(rois), head, "mean_diff_log10", "roi_group", *shared)[1]
        )
        if comps := list(replicated.get(band, ())):
            columns = [source_pos[source] for source in sources_by_band[band]]
            weights = np.asarray(components[band], dtype=float)[[comp - 1 for comp in comps]]
            signs = np.array([display_signs.get((band, comp), 1.0) for comp in comps])
            scores = project_basis(10.0 * values[:, columns], weights, np.zeros(len(columns)))
            frames["pcs"].append(
                _tonic_effects(scores * signs, comps, head, "mean_diff_db", "component", *shared)[1]
            )
    tables = {}
    for name, parts in frames.items():
        family = () if name == "pcs" else ("band",)
        table = pd.concat(parts, ignore_index=True)
        table = grouped_p_adjust(table, family, p_col="p_run_perm", q_col="q_fdr")
        tables[name] = grouped_p_adjust(table, family, p_col="order_adj_p", q_col="order_adj_q_fdr")
    clusters = pd.DataFrame(cluster_list).rename(columns={"mean_diff": "mean_diff_log10"})
    tables["clusters"] = cluster_p_adjust(clusters, ["band"])
    tables["regions"] = attach_cluster_p(
        tables["regions"], tables["clusters"], "region_name", ["band"]
    )
    return tables


def subject_feedback_prep(
    trials: pd.DataFrame,
    times: np.ndarray,
    sentinels: Mapping[str, np.ndarray],
    spd: np.ndarray,
    *,
    shift_s: float = 0.0,
) -> dict[str, Any]:
    """Trial rows and eye-movement-adjusted designs of the feedback effects, and sentinel effects.

    ``effects`` maps each effect to its trial mask and design (effect first, then covariates):
    ``error_minus_correct`` on all eligible trials (without ``shift_s``), and ``beta_spd``, the
    slope on the chosen side's success probability at commitment on error trials.
    """
    curve, cluster, scalar = (
        window_mask(times, window_s, tol=const.WINDOW_TOL_S)
        for window_s in (
            const.FEEDBACK_CURVE_WINDOW_S,
            const.FEEDBACK_CLUSTER_WINDOW_S,
            const.FEEDBACK_SCALAR_WINDOW_S,
        )
    )
    eye = [sentinels["veog"], sentinels["heog"]]
    eye_power = _root_mean_square(eye, cluster)
    in_task = trials["condition"].isin(const.TASK_CONDITIONS).to_numpy(dtype=bool)
    eligible = trials.eval(const.ELIGIBLE_QUERY).to_numpy(dtype=bool) & in_task
    eligible &= trials["isCorrect"].notna().to_numpy(dtype=bool)
    is_error = (~trials["isCorrect"].fillna(True).astype(bool)).to_numpy(dtype=bool)
    dt_s = trials["dt_ms"].to_numpy(dtype=float) / 1000.0
    errors = eligible & is_error & (dt_s > 0) & np.isfinite(spd)
    is_fast = trials["condition"].eq(const.FAST_CONDITION).to_numpy(dtype=float)
    designs = {
        "beta_spd": (errors, np.column_stack([spd[errors], np.log(dt_s[errors]), is_fast[errors]]))
    }
    if not shift_s:
        error_term = is_error[eligible].astype(float)[:, None]
        designs = {"error_minus_correct": (eligible, error_term), **designs}
    rim = [finite_mean(sentinels[name][:, scalar], axis=1) for name in const.SENTINEL_RIM_BANDS_HZ]
    sentinel_values = np.column_stack([_root_mean_square(eye, scalar), *rim])
    return {
        "curve": curve,
        "times": times[curve],
        "outcome_rows": {} if shift_s else (eligible & is_error, eligible & ~is_error),
        "effects": {
            name: (rows, np.column_stack([design, eye_power[rows]]))
            for name, (rows, design) in designs.items()
        },
        "sentinels": {
            name: ols_beta(sentinel_values[rows], design)
            for name, (rows, design) in designs.items()
        },
    }


def subject_feedback_band(
    power: np.ndarray,
    prep: Mapping[str, Any],
    rois: Mapping[str, np.ndarray],
    basis: tuple[np.ndarray, np.ndarray, Sequence[int]],
) -> dict[str, Any]:
    """One participant and band's feedback effects, and component scores on errors and correct."""
    times, power = prep["times"], np.swapaxes(power[:, :, prep["curve"]], 1, 2)
    cluster = window_mask(times, const.FEEDBACK_CLUSTER_WINDOW_S, tol=const.WINDOW_TOL_S)
    scalar = window_mask(times, const.FEEDBACK_SCALAR_WINDOW_S, tol=const.WINDOW_TOL_S)
    roi_power = roi_means(power, rois)
    out: dict[str, Any] = {}
    for name, (rows, design) in prep["effects"].items():
        regions = ols_beta(power[rows][:, cluster], design).astype(np.float32)
        roi_effect = ols_beta(roi_power[rows], design).astype(np.float32)
        out[name] = {
            "regions": regions,
            "rois": roi_effect,
            "region_window": finite_mean(regions[scalar[cluster]]),
            "roi_window": finite_mean(roi_effect[scalar]),
        }
    if prep["outcome_rows"]:
        components, mean, columns = basis
        means = [finite_mean(power[rows][..., columns]) for rows in prep["outcome_rows"]]
        out["pc_scores"] = project_basis(np.stack(means), components, mean).astype(np.float32)
    return out


def _feedback_pc_tables(
    by_band: Mapping[str, Mapping[str, Any]],
    times: np.ndarray,
    replicated: Mapping[str, Sequence[int]],
    display_signs: Mapping[tuple[str, int], float],
    seed_seq: np.random.SeedSequence,
    n_jobs: int,
) -> dict[str, pd.DataFrame]:
    """Error against correct scores of the replicated components, and their frontal-theta match."""
    cluster = window_mask(times, const.FEEDBACK_CLUSTER_WINDOW_S, tol=const.WINDOW_TOL_S)
    cluster_list: list[dict[str, Any]] = []
    curves: list[pd.DataFrame] = []
    effect: dict[tuple[str, str], np.ndarray] = {}
    for band, comps in replicated.items():
        scores = by_band[band]["pc_scores"]
        effect["error_minus_correct", band] = (scores[:, 0] - scores[:, 1])[:, cluster]
        for comp in comps:
            signed = display_signs.get((band, comp), 1.0) * scores[..., comp - 1]
            diff = signed[:, 0] - signed[:, 1]
            head = {"band": band, "component": comp}
            cluster_list += cluster_rows(
                diff[:, cluster],
                times[cluster],
                {**head, "contrast": "error_minus_correct"},
                seed_seq,
                n_jobs,
            )
            half = [*within_participant_ci95(signed), np.full(times.size, np.nan)]
            values = {"error": signed[:, 0], "correct": signed[:, 1], "error_minus_correct": diff}
            curves += [
                curve_table(arr, times, {**head, "condition_label": label}, "mean_score").assign(
                    within_ci95_half=ci_half
                )
                for (label, arr), ci_half in zip(values.items(), half, strict=True)
            ]
    if not curves:
        return {}
    theta: dict[tuple[str, str, str], np.ndarray] = {}
    if "theta" in by_band:
        theta_rois = by_band["theta"]["error_minus_correct"]["rois"]
        theta["error_minus_correct", "theta", "frontal_theta"] = theta_rois[:, cluster, 0]
    return {
        "pc_error_vs_correct_clusters": cluster_p_adjust(
            pd.DataFrame(cluster_list), ["band", "component"]
        ),
        "pc_error_vs_correct_curves": pd.concat(curves, ignore_index=True),
        "frontal_theta_vs_pc_corr": pc_alignment_table(
            theta,
            effect,
            replicated,
            display_signs,
            lock="feedback",
        ),
    }


def feedback_tables(
    by_band: Mapping[str, Mapping[str, Any]],
    sentinels: Mapping[str, np.ndarray],
    times: np.ndarray,
    sources: Sequence[str],
    replicated: Mapping[str, Sequence[int]],
    display_signs: Mapping[tuple[str, int], float],
    adj_360: Any,
    stream: str,
    seed: int = const.FEEDBACK_SEED,
    n_jobs: int = 1,
) -> dict[str, pd.DataFrame]:
    """Feedback effects on parcels, cortical regions, sentinels and replicated components.

    Every parcel and cortical-region effect is adjusted for eye movements (both EOG channels).
    """
    seed_seq = np.random.SeedSequence(seed)
    cluster = window_mask(times, const.FEEDBACK_CLUSTER_WINDOW_S, tol=const.WINDOW_TOL_S)
    window_s = const.FEEDBACK_SCALAR_WINDOW_S
    parts: dict[str, list[pd.DataFrame]] = defaultdict(list)
    for name, values in sentinels.items():
        head = {"stream": stream, "test_name": name}
        head |= {"window_start_s": window_s[0], "window_end_s": window_s[1]}
        table = one_sample_table(values, const.SENTINEL_NAMES, head, "mean_val", "sentinel")
        parts["sentinel_feedback_summary"].append(grouped_p_adjust(table, q_col="q_fdr"))
        tables = regional_effect_tables(
            {band: data[name] for band, data in by_band.items()},
            times[cluster],
            times,
            window_s,
            {"test_name": name},
            "mean_val",
            sources,
            list(rois_360(sources, frontal_theta=True)),
            adj_360,
            seed_seq,
            n_jobs,
        )
        for key, frame in tables.items():
            parts[f"regional_feedback_{key}"].append(frame)
    out = {key: pd.concat(frames, ignore_index=True) for key, frames in parts.items()}
    if "error_minus_correct" in sentinels:
        out |= _feedback_pc_tables(by_band, times, replicated, display_signs, seed_seq, n_jobs)
    return out


def subject_prepress_dt_band(
    power: np.ndarray, times: np.ndarray, meta: pd.DataFrame, rois: Mapping[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """One participant and band's slopes on log decision time over the second before the press."""
    window = window_mask(times, const.PREPRESS_DT_WINDOW_S, tol=const.WINDOW_TOL_S)
    level = window_mask(times[window], const.LEVEL_WINDOW_S, tol=const.WINDOW_TOL_S)
    values = np.swapaxes(power[meta.index][:, :, window], 1, 2)
    slope = fit_log_dt_slope(
        values.reshape(len(meta), -1), meta, include_speed=True, include_side=True
    )
    regions = slope.astype(np.float32).reshape(values.shape[1:])
    region_window = finite_mean(regions[level])
    return {
        "regions": regions,
        "rois": roi_means(regions, rois),
        "region_window": region_window,
        "roi_window": roi_means(region_window, rois),
    }


def _decisive_unsettled_trials(
    trials: pd.DataFrame, behavior_by_run: Mapping[tuple[str, int], pd.DataFrame]
) -> tuple[np.ndarray, np.ndarray, int]:
    """Slow trials pressed before the decisive token: rows, token time from press (s).

    The third value counts the Slow trials pressed after it, which are left out.
    """
    joined = join_stage1_token_times(trials, behavior_by_run)
    usable = (
        trials.eval(const.ELIGIBLE_QUERY).to_numpy(dtype=bool)
        & trials["condition"].eq(const.SLOW_CONDITION).to_numpy(dtype=bool)
        & trials["design_time_alignment_valid"].astype(bool).to_numpy(dtype=bool)
        & (~trials["token_log_short"].astype(bool)).to_numpy(dtype=bool)
        & trials["isCorrect"].notna().to_numpy(dtype=bool)
        & (trials["dt_ms"].to_numpy(dtype=float) > 0)
        & trials["spd"].notna().to_numpy(dtype=bool)
        & joined["tTime"].notna().to_numpy(dtype=bool)
        & np.isfinite(joined["tEnterTarget"].to_numpy(dtype=float))
    )
    rows = np.flatnonzero(usable)
    from_press = np.array(
        [
            (row.tTime[decisive_token_index(parse_token_directions(row.token_directions)) - 1])
            - row.tEnterTarget
            for row in joined.iloc[rows].itertuples()
        ],
        dtype=float,
    )
    unsettled = from_press > 0.0
    return rows[unsettled], from_press[unsettled] / 1000.0, int((~unsettled).sum())


def subject_decisive_prep(
    trials: pd.DataFrame,
    times: np.ndarray,
    sentinels: Mapping[str, np.ndarray],
    behavior_by_run: Mapping[tuple[str, int], pd.DataFrame],
) -> dict[str, Any]:
    """Trials, sample times and design of Slow errors against correct around the decisive token.

    ``counts`` holds the numbers of trials and whether both outcomes reach the minimum.
    """
    start, end = const.DECISIVE_TOKEN_WINDOW_S
    step = float(np.median(np.diff(times)))
    grid = np.round(start + np.arange(round((end - start) / step) + 1) * step, 6)
    window = window_mask(grid, const.DECISIVE_TOKEN_SCALAR_WINDOW_S, tol=const.WINDOW_TOL_S)
    rows, token_s, settled = _decisive_unsettled_trials(trials, behavior_by_run)
    sampling = {
        "start_s": times[0],
        "step_s": step,
        "wanted_s": grid[None, :] + token_s[:, None],
        "edge": const.WINDOW_TOL_S / step,
    }
    used = trials.iloc[rows]
    is_error = (~used["isCorrect"].astype(bool)).to_numpy(dtype=float)
    eye = [nearest_samples(sentinels[name][rows], **sampling) for name in ("veog", "heog")]
    eye_power = _root_mean_square(eye, window)
    recorded = np.isfinite(eye_power).all(axis=1)
    n_error = int((is_error[recorded] == 1).sum())
    n_correct = int((is_error[recorded] == 0).sum())
    log_dt = np.log(used["dt_ms"].to_numpy(dtype=float) / 1000.0)
    spd = used["spd"].to_numpy(dtype=float)
    return {
        "times": grid,
        "window": window,
        "rows": rows,
        "sampling": sampling,
        "design": np.column_stack([is_error, spd, log_dt, eye_power]),
        "counts": {
            "usable": min(n_error, n_correct) >= const.DECISIVE_TOKEN_MIN_TRIALS,
            "n_err": n_error,
            "n_cor": n_correct,
            "settled_excluded": settled,
        },
    }


def subject_decisive_band(
    power: np.ndarray, prep: Mapping[str, Any], rois: Mapping[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """One participant and band's Slow error minus correct around the decisive token."""
    at_press = np.swapaxes(power[prep["rows"]], 1, 2)
    regions = nearest_samples(at_press, **prep["sampling"])
    roi_power = roi_means(regions, rois)
    values = {
        "regions": regions,
        "rois": roi_power,
        "region_window": finite_mean(regions[:, prep["window"]], axis=1),
        "roi_window": finite_mean(roi_power[:, prep["window"]], axis=1),
    }
    min_grp = const.DECISIVE_TOKEN_MIN_TRIALS
    return {
        name: ols_beta(arr, prep["design"], min_grp=min_grp).astype(np.float32)
        for name, arr in values.items()
    }


__all__ = [
    "feedback_tables",
    "regional_effect_tables",
    "rois_360",
    "subject_decisive_band",
    "subject_decisive_prep",
    "subject_feedback_band",
    "subject_feedback_prep",
    "subject_prepress_dt_band",
    "tonic_baseline_tables",
]
