"""Whole-cortex regional power analyses: tonic baselines, feedback responses, and decisive tokens."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from coco_pipe.dim_reduction import project_basis, window_mask
import numpy as np
import pandas as pd

from meg_tokens.analysis.lateralization import (
    attach_cluster_p,
    cluster_rows,
    curve_table,
    one_sample_table,
    roi_columns,
    roi_means,
)
from meg_tokens.analysis.trials import join_stage1_token_times, nearest_samples
from meg_tokens.behavior.math.inference import (
    adjust_p,
    finite_mean,
    group_adjusted_mean,
    label_permutation_p,
    ols_beta,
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
    times: np.ndarray,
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

    Each band holds participant effects: ``regions`` (participants x ``times`` x 360), their
    values over ``window_s``, ``region_window`` and ``roi_window``, and optionally ``rois``
    (participants x ``times`` x cortical regions). Returns spatiotemporal ``clusters`` (BH across
    bands), window ``maps`` with each parcel's cluster p (BH over parcels within band), window
    ``rois`` (BH over bands and cortical regions) and, from ``rois``, ``roi_curves``.
    """
    cluster_list: list[dict[str, Any]] = []
    frames: dict[str, list[pd.DataFrame]] = defaultdict(list)
    window = {"window_start_s": window_s[0], "window_end_s": window_s[1]}
    for band, effect in by_band.items():
        head = {"band": band, **prefix}
        cluster_list += cluster_rows(
            effect["regions"],
            times,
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
        if "rois" in effect:
            frames["roi_curves"] += [
                curve_table(effect["rois"][..., i], times, {**head, "roi_group": roi}, mean_col)
                for i, roi in enumerate(rois)
            ]
    tables = {name: pd.concat(parts, ignore_index=True) for name, parts in frames.items()}
    clusters = pd.DataFrame(cluster_list).rename(columns={"mean_diff": mean_col})
    tables["clusters"] = adjust_p(clusters, unit=["band"], p_col="p_cluster")
    maps = adjust_p(tables["maps"], ["band"])
    tables["maps"] = attach_cluster_p(maps, tables["clusters"], "region_name", ["band"])
    tables["rois"] = adjust_p(tables["rois"])
    return tables


def log_run_baselines(
    run_baselines: Mapping[str, Any],
) -> tuple[np.ndarray, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Log10 baseline power (runs x bands x parcels) and each participant's Fast and Slow rows."""
    runs = pd.DataFrame({key: run_baselines[key] for key in ("subject", "condition")})
    rows = runs.groupby(["subject", "condition"]).indices
    splits = {
        subject: tuple(rows[subject, condition] for condition in const.TASK_CONDITIONS)
        for subject in runs["subject"].unique()
    }
    return np.log10(run_baselines["b_run_linear"]), splits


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
    """Fast minus Slow of baseline power per run (dB), on parcels, cortical regions and PCs.

    The test shuffles the speed labels of the runs within each participant (``p_run_perm``,
    adjusted as ``q_fdr``); ``clusters`` tests neighbouring parcels together. ``order_adj_*`` is
    the same difference adjusted for which speed the participant did first. BH runs within band
    for parcels and cortical regions, and over all bands for the components.
    """
    log_power, runs = log_run_baselines(run_baselines)
    splits = list(runs.values())
    fast_key = const.CONDITION_KEYS[const.FAST_CONDITION]
    fast_first = np.array([first_condition[subject] == fast_key for subject in runs])
    sources = list(run_baselines["sources"])
    rois, source_pos = rois_360(sources), index_by_name(sources)
    seed_seq = np.random.SeedSequence(seed)
    cluster_list: list[dict[str, Any]] = []
    frames: dict[str, list[pd.DataFrame]] = defaultdict(list)
    for band_i, band in enumerate(run_baselines["bands"]):
        power_db = 10.0 * log_power[:, band_i]
        levels = {
            "regions": ("region_name", sources, power_db),
            "rois": ("roi_group", list(rois), roi_means(power_db, rois)),
        }
        if comps := list(replicated.get(band, ())):
            columns = [source_pos[source] for source in sources_by_band[band]]
            weights = components[band][[comp - 1 for comp in comps]]
            signs = [display_signs[band, comp] for comp in comps]
            scores = project_basis(power_db[:, columns], weights, np.zeros(len(columns)))
            levels["pcs"] = ("component", comps, scores * signs)
        for level, (name_col, names, values) in levels.items():
            diffs = np.stack([values[fast].mean(0) - values[slow].mean(0) for fast, slow in splits])
            table = one_sample_table(diffs, names, {"band": band}, "mean_diff_db", name_col)
            table = table.drop(columns=["t", "p"])
            table["p_run_perm"] = label_permutation_p(
                values, splits, const.CLUSTER_N_PERMUTATIONS, seed_seq
            )
            adjusted = pd.DataFrame([group_adjusted_mean(diff, fast_first) for diff in diffs.T])
            adjusted = adjusted.drop(columns="n_subjects").add_prefix("order_adj_")
            frames[level].append(table.join(adjusted))
            if level == "regions":
                cluster_list += cluster_rows(
                    diffs,
                    None,
                    {"band": band},
                    seed_seq,
                    n_jobs,
                    adjacency=adj_360,
                    space_labels=sources,
                )
    tables = {}
    for level, parts in frames.items():
        family = () if level == "pcs" else ("band",)
        table = adjust_p(pd.concat(parts, ignore_index=True), family, p_col="p_run_perm")
        tables[level] = adjust_p(table, family, p_col="order_adj_p", q_col="order_adj_q_fdr")
    clusters = pd.DataFrame(cluster_list).rename(columns={"mean_diff": "mean_diff_db"})
    tables["clusters"] = adjust_p(clusters, unit=["band"], p_col="p_cluster")
    return tables


def subject_feedback_prep(
    trials: pd.DataFrame,
    times: np.ndarray,
    sentinels: Mapping[str, np.ndarray],
    spd: np.ndarray,
    *,
    shift_s: float = 0.0,
) -> dict[str, Any]:
    """Trial rows and designs of the feedback effects, and the same effects on the sentinels.

    ``effects`` maps each effect to its trial mask and design (effect first, then covariates):
    ``error_minus_correct`` on all eligible trials, with log decision time, speed block and trial
    type as covariates, and ``beta_spd``, the slope on the chosen side's success probability at
    commitment on error trials, with log decision time and speed block. Both are adjusted for
    the power of the two EOG channels. ``blocks`` holds the first effect in Fast and in Slow.
    With ``shift_s``, only the slope is computed.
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
    dt_s = trials["dt_ms"].to_numpy(dtype=float) / 1000.0
    eligible = trials.eval(const.ELIGIBLE_QUERY) & trials["condition"].isin(const.TASK_CONDITIONS)
    eligible = (eligible & trials["isCorrect"].notna()).to_numpy(dtype=bool) & (dt_s > 0)
    is_error = trials["isCorrect"].eq(False).to_numpy(dtype=bool)
    is_fast = trials["condition"].eq(const.FAST_CONDITION).to_numpy(dtype=bool)
    log_dt = np.log(np.where(eligible, dt_s, np.nan))
    types = pd.get_dummies(trials["trial_class_name"], drop_first=True, dtype=float)
    designs = {"beta_spd": (eligible & is_error & np.isfinite(spd), [spd, log_dt, is_fast])}
    if not shift_s:
        outcome = [is_error, log_dt, is_fast, types]
        designs = {"error_minus_correct": (eligible, outcome), **designs}
    designs = {name: (rows, np.column_stack(x)[rows]) for name, (rows, x) in designs.items()}
    eye_power = _root_mean_square(eye, cluster)
    effects = {
        name: (rows, np.column_stack([design, eye_power[rows]]))
        for name, (rows, design) in designs.items()
    }
    rim = [finite_mean(sentinels[name][:, scalar], axis=1) for name in const.SENTINEL_RIM_BANDS_HZ]
    sentinel_values = np.column_stack([_root_mean_square(eye, scalar), *rim])
    return {
        "curve": curve,
        "times": times[curve],
        "blocks": [] if shift_s else [is_fast[eligible], ~is_fast[eligible]],
        "effects": effects,
        "sentinels": {
            name: ols_beta(sentinel_values[rows], design)
            for name, (rows, design) in designs.items()
        },
    }


def _outcome_scores(scores: np.ndarray, design: np.ndarray) -> np.ndarray:
    """Error and correct scores (first axis) at the average covariates of the trials.

    The fitted line passes through the average trial, so the correct score is the overall mean
    minus the error effect times the share of errors.
    """
    complete = np.isfinite(scores).all(axis=(1, 2)) & np.isfinite(design).all(axis=1)
    scores, design = scores[complete], design[complete]
    effect = ols_beta(scores, design)
    correct = scores.mean(axis=0) - design[:, 0].mean() * effect
    return np.stack([correct + effect, correct])


def subject_feedback_band(
    power: np.ndarray,
    prep: Mapping[str, Any],
    rois: Mapping[str, np.ndarray],
    basis: tuple[np.ndarray, np.ndarray, Sequence[int]] | None,
) -> dict[str, Any]:
    """One participant and band's feedback effects.

    ``pc_scores`` (blocks x error and correct x times x components) is there without ``shift_s``.
    """
    times, power = prep["times"], np.swapaxes(power[:, :, prep["curve"]], 1, 2)
    cluster = window_mask(times, const.FEEDBACK_CLUSTER_WINDOW_S, tol=const.WINDOW_TOL_S)
    scalar = window_mask(times[cluster], const.FEEDBACK_SCALAR_WINDOW_S, tol=const.WINDOW_TOL_S)
    out: dict[str, Any] = {}
    for name, (rows, design) in prep["effects"].items():
        regions = ols_beta(power[rows][:, cluster], design).astype(np.float32)
        window = finite_mean(regions[scalar])
        out[name] = {
            "regions": regions,
            "region_window": window,
            "roi_window": roi_means(window, rois),
        }
    if prep["blocks"]:
        components, mean, columns = basis
        rows, design = prep["effects"]["error_minus_correct"]
        scores = project_basis(power[rows][..., columns], components, mean)
        out["pc_scores"] = np.stack(
            [_outcome_scores(scores[block], design[block]) for block in prep["blocks"]]
        ).astype(np.float32)
    return out


def _feedback_pc_tables(
    by_band: Mapping[str, Mapping[str, Any]],
    times: np.ndarray,
    replicated: Mapping[str, Sequence[int]],
    display_signs: Mapping[tuple[str, int], float],
    seed_seq: np.random.SeedSequence,
    n_jobs: int,
) -> dict[str, pd.DataFrame]:
    """Error and correct scores of the replicated components after feedback, by speed block.

    ``paths`` holds both scores as the change from feedback, ``curves`` and ``clusters`` error
    minus correct, and ``windows`` its mean over the two blocks in the scalar window.
    """
    cluster = window_mask(times, const.FEEDBACK_CLUSTER_WINDOW_S, tol=const.WINDOW_TOL_S)
    scalar = window_mask(times, const.FEEDBACK_SCALAR_WINDOW_S, tol=const.WINDOW_TOL_S)
    after = times[cluster]
    cluster_list: list[dict[str, Any]] = []
    frames: dict[str, list[pd.DataFrame]] = defaultdict(list)
    for band, component in ((band, comp) for band, comps in replicated.items() for comp in comps):
        scores = by_band[band]["pc_scores"][..., component - 1]
        scores = display_signs.get((band, component), 1.0) * scores
        difference = scores[:, :, 0] - scores[:, :, 1]
        path = scores[..., cluster].mean(axis=0)
        path = path - path[..., :1]
        head = {"band": band, "component": component}
        for i, level in enumerate(const.TASK_CONDITIONS):
            key = {**head, "level": level}
            frames["curves"].append(curve_table(difference[:, i], times, key, "mean_diff"))
            cluster_list += cluster_rows(difference[:, i][:, cluster], after, key, seed_seq, n_jobs)
            frames["paths"] += [
                pd.DataFrame({**key, "outcome": outcome, "time_s": after, "mean_score": values})
                for outcome, values in zip(("error", "correct"), path[i], strict=True)
            ]
        window = difference[..., scalar].mean(axis=(1, 2))[:, None]
        frames["windows"].append(
            one_sample_table(window, [component], {"band": band}, "mean_diff", "component")
        )
    if not frames:
        return {}
    tables = {name: pd.concat(parts, ignore_index=True) for name, parts in frames.items()}
    tables["windows"] = adjust_p(tables["windows"])
    tables["clusters"] = adjust_p(
        pd.DataFrame(cluster_list), unit=["band", "component", "level"], p_col="p_cluster"
    )
    return {f"pc_error_vs_correct_{name}": table for name, table in tables.items()}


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
    """Feedback effects on parcels, cortical regions, sentinels and replicated components."""
    seed_seq = np.random.SeedSequence(seed)
    cluster = window_mask(times, const.FEEDBACK_CLUSTER_WINDOW_S, tol=const.WINDOW_TOL_S)
    window_s = const.FEEDBACK_SCALAR_WINDOW_S
    parts: dict[str, list[pd.DataFrame]] = defaultdict(list)
    for name, values in sentinels.items():
        head = {"stream": stream, "test_name": name}
        head |= {"window_start_s": window_s[0], "window_end_s": window_s[1]}
        table = one_sample_table(values, const.SENTINEL_NAMES, head, "mean_val", "sentinel")
        parts["sentinel_feedback_summary"].append(adjust_p(table))
        tables = regional_effect_tables(
            {band: data[name] for band, data in by_band.items()},
            times[cluster],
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
    "log_run_baselines",
    "feedback_tables",
    "regional_effect_tables",
    "rois_360",
    "subject_decisive_band",
    "subject_decisive_prep",
    "subject_feedback_band",
    "subject_feedback_prep",
    "tonic_baseline_tables",
]
