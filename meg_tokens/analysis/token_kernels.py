"""Whole-cortex, paired-hemisphere, component, and sentinel token-sensitivity kernels."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from coco_pipe.dim_reduction import window_mask
import numpy as np
import pandas as pd

from meg_tokens.analysis.lateralization import (
    attach_cluster_p,
    cluster_rows,
    curve_table,
    one_sample_table,
    pair_difference,
    roi_columns,
    roi_means,
)
from meg_tokens.analysis.trials import full_token_sequence, nearest_samples, token_event_trials
from meg_tokens.behavior.math.evidence import token_lead_profile
from meg_tokens.behavior.math.inference import (
    adjust_p,
    finite_mean,
    ols_beta,
    one_sample_array_statistics,
    root_mean_square,
    subject_summary_row,
    within_participant_ci95,
)
from meg_tokens.behavior.math.probability import TOTAL_TOKENS
from meg_tokens.core import constants as const


@dataclass(frozen=True)
class KernelInputs:
    """Metadata and settings shared across token-kernel group summaries."""

    subjects: Sequence[str]
    sources: Sequence[str]
    stems: Sequence[str]
    adj_360: Any
    adj_180: Any
    stream: str
    replicated: Mapping[str, Sequence[int]] = field(default_factory=dict)
    display_signs: Mapping[tuple[str, int], float] = field(default_factory=dict)
    seed: int = const.TOKEN_KERNEL_SEED
    n_permutations: int = const.CLUSTER_N_PERMUTATIONS
    n_jobs: int = 1


def _following_columns(
    e_all: np.ndarray, d_signed: np.ndarray, k: int, is_fast: bool, end_s: float
) -> list[float]:
    """Signed directions of following tokens inside the window plus Fast-burst net sum."""
    indiv: list[float] = []
    burst_net = 0.0
    limit = e_all[k] + end_s + const.WINDOW_TOL_S
    for j in range(k + 1, TOTAL_TOKENS):
        if e_all[j] > limit:
            break
        if is_fast and e_all[j] > 0.0:
            burst_net += float(d_signed[j])
        else:
            indiv.append(float(d_signed[j]))
    cap = const.TOKEN_KERNEL_MAX_FOLLOWING_SLOTS
    if len(indiv) > cap:
        raise ValueError(f"Found {len(indiv)} following tokens in window; cap is {cap}.")
    indiv.extend([0.0] * (cap - len(indiv)))
    return [*indiv, burst_net]


def prepare_token_events(
    trials: pd.DataFrame,
    behavior_by_run: Mapping[tuple[str, int], pd.DataFrame],
    times: np.ndarray,
    *,
    shift_s: float = 0.0,
) -> dict[str, Any]:
    """Build focal token events, periods, and following-token design on the press clock."""
    joined, usable_rows = token_event_trials(trials, behavior_by_run)
    step = float(np.median(np.diff(times)))
    start = const.TOKEN_KERNEL_WINDOW_S[0]
    end = const.TOKEN_KERNEL_WINDOW_S[1]
    lags = np.round(start + np.arange(round((end - start) / step) + 1) * step, 6)
    t_min = float(times[0])
    t_max = float(times[-1])
    tol = const.WINDOW_TOL_S

    trial_rows: list[int] = []
    token_s: list[float] = []
    design_rows: list[list[float]] = []
    period_flags: dict[str, list[bool]] = {p: [] for p in (*const.TOKEN_KERNEL_PERIODS, "pre_slow")}
    n_epoch_excluded = 0
    for row_idx in usable_rows:
        row = joined.iloc[row_idx]
        seq = full_token_sequence(row)
        if seq is None:
            continue
        dirs_raw, t_tok = seq
        profile = token_lead_profile(dirs_raw, target=1)
        lead_before = np.array([0, *profile[:-1]], dtype=float)
        d_signed = np.diff([0, *profile]).astype(float)
        e_all = (t_tok - float(row["tEnterTarget"])) / 1000.0
        is_fast = str(row["condition"]) == const.FAST_CONDITION
        hand_sign = 1.0 if int(row["choice_side"]) == 1 else -1.0
        commit_rel = -float(row["motor_baseline_ms"]) / 1000.0 + float(shift_s)
        for k in range(TOTAL_TOKENS):
            e_k = float(e_all[k])
            if is_fast and e_k > 0.0:
                continue
            if e_k + start < t_min - tol or e_k + end > t_max + tol:
                n_epoch_excluded += 1
                continue
            follow = _following_columns(e_all, d_signed, k, is_fast, end)
            trial_rows.append(int(row_idx))
            token_s.append(e_k)
            design_rows.append(
                [float(d_signed[k]), hand_sign, float(lead_before[k]), float(is_fast), *follow]
            )
            period_flags["pre"].append(e_k < commit_rel)
            period_flags["pre_slow"].append((not is_fast) and e_k < commit_rel)
            period_flags["post"].append(e_k >= commit_rel)
            period_flags["post_premove"].append(
                commit_rel <= e_k <= -const.TOKEN_KERNEL_PREMOVE_MARGIN_S
            )
            period_flags["after_press_slow"].append((not is_fast) and (e_k > 0.0))

    n_cols = 4 + const.TOKEN_KERNEL_MAX_FOLLOWING_SLOTS + 1
    token_arr = np.asarray(token_s, dtype=float)
    design = np.asarray(design_rows, dtype=float) if design_rows else np.empty((0, n_cols))
    sampling = {
        "start_s": t_min,
        "step_s": step,
        "wanted_s": token_arr[:, None] + lags[None, :],
        "edge": tol / step,
    }
    return {
        "trial_row": np.asarray(trial_rows, dtype=int),
        "token_s": token_arr,
        "lags": lags,
        "design": design,
        "periods": {p: np.asarray(flags, dtype=bool) for p, flags in period_flags.items()},
        "sampling": sampling,
        "n_epoch_excluded": n_epoch_excluded,
    }


def subtract_press_mean(values: np.ndarray, trials: pd.DataFrame) -> np.ndarray:
    """Subtract each speed x chosen-hand press-locked mean across primary-eligible trials."""
    arr = np.asarray(values, dtype=float)
    out = np.full(arr.shape, np.nan, dtype=float)
    for query in const.FIT_GROUP_QUERIES.values():
        mask = trials.eval(query).to_numpy(dtype=bool)
        if mask.any():
            out[mask] = arr[mask] - finite_mean(arr[mask], axis=0)
    return out


def prepare_eye_covariates(
    sentinels: Mapping[str, np.ndarray],
    trials: pd.DataFrame,
    events: Mapping[str, Any],
) -> dict[str, np.ndarray]:
    """Press-corrected per-token VEOG/HEOG RMS and lag-matched signed HEOG/VEOG."""
    n_events = len(events["trial_row"])
    n_lags = len(events["lags"])
    if n_events == 0:
        return {"rms": np.empty((0, 2)), "signed": np.empty((0, n_lags, 2))}
    corr = {
        name: subtract_press_mean(sentinels[name], trials)
        for name in const.TOKEN_KERNEL_EYE_CHANNELS
    }
    tok = {
        name: nearest_samples(corr[name][events["trial_row"]], **events["sampling"])
        for name in corr
    }
    return {
        "rms": root_mean_square([tok["veog"], tok["heog"]]),
        "signed": np.stack([tok["heog"], tok["veog"]], axis=-1),
    }


def _fit_period_ols(
    y_tokens: np.ndarray,
    base_design: np.ndarray,
    eye_rms: np.ndarray | None = None,
    eye_signed: np.ndarray | None = None,
    *,
    columns: int | Sequence[int] = 0,
) -> tuple[np.ndarray, int, int]:
    """Fit token-event OLS slope(s) across lags on complete event windows."""
    complete = np.isfinite(y_tokens).all(axis=(1, 2)) & np.isfinite(base_design).all(axis=1)
    if eye_rms is not None and eye_signed is not None:
        complete &= np.isfinite(eye_rms).all(axis=1) & np.isfinite(eye_signed).all(axis=(1, 2))
    n_retained = int(complete.sum())
    n_excluded = int((~complete).sum())
    y_ok = y_tokens[complete]
    x_ok = base_design[complete]
    if eye_rms is None or eye_signed is None:
        design = x_ok
    else:
        static = np.column_stack([x_ok, eye_rms[complete]])
        n_lags = y_tokens.shape[1]
        static_3d = np.broadcast_to(static[:, None, :], (n_retained, n_lags, static.shape[1]))
        design = np.concatenate([static_3d, eye_signed[complete]], axis=2)
    return ols_beta(y_ok, design, column=columns), n_retained, n_excluded


def subject_token_kernels(
    values: np.ndarray,
    trials: pd.DataFrame,
    events: Mapping[str, Any],
    *,
    eye_covariates: Mapping[str, np.ndarray] | None = None,
    include_lead: bool = False,
) -> dict[str, Any]:
    """Press-correct ``values`` ``(trials, times, targets)`` and fit period token kernels."""
    corrected = subtract_press_mean(values, trials)
    n_lags = len(events["lags"])
    n_targets = corrected.shape[2]
    betas: dict[str, np.ndarray] = {}
    lead_betas: dict[str, np.ndarray] = {}
    n_events: dict[str, int] = {}
    n_corr_excluded: dict[str, int] = {}
    columns: int | tuple[int, int] = (0, 2) if include_lead else 0
    for period, p_mask in events["periods"].items():
        if not p_mask.any():
            betas[period] = np.full((n_lags, n_targets), np.nan, dtype=float)
            if include_lead:
                lead_betas[period] = np.full((n_lags, n_targets), np.nan, dtype=float)
            n_events[period] = 0
            n_corr_excluded[period] = 0
            continue
        sampling = {
            **events["sampling"],
            "wanted_s": events["sampling"]["wanted_s"][p_mask],
        }
        y_tok = nearest_samples(corrected[events["trial_row"][p_mask]], **sampling)
        rms = eye_covariates["rms"][p_mask] if eye_covariates is not None else None
        signed = eye_covariates["signed"][p_mask] if eye_covariates is not None else None
        coef, n_ret, n_exc = _fit_period_ols(
            y_tok, events["design"][p_mask], rms, signed, columns=columns
        )
        if include_lead:
            betas[period] = coef[0]
            lead_betas[period] = coef[1]
        else:
            betas[period] = coef
        n_events[period] = n_ret
        n_corr_excluded[period] = n_exc
    out: dict[str, Any] = {
        "betas": betas,
        "n_events": n_events,
        "n_correction_excluded": n_corr_excluded,
        "n_epoch_excluded": int(events["n_epoch_excluded"]),
    }
    if include_lead:
        out["lead_betas"] = lead_betas
    return out


def _period_contrasts(betas: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Build the five token-kernel contrasts from the four period arrays."""
    return {
        "pre": betas["pre"],
        "post_premove": betas["post_premove"],
        "after_press_slow": betas["after_press_slow"],
        "pre_minus_post": betas["pre"] - betas["post"],
        "pre_minus_post_premove": betas["pre"] - betas["post_premove"],
    }


def _period_curves(
    betas: Mapping[str, np.ndarray],
    res: Mapping[str, Any],
    lags: np.ndarray,
    targets: Sequence[Any],
    prefix: Mapping[str, Any],
    *,
    target_col: str = "target",
) -> pd.DataFrame:
    """Period curves with Student-t 95% CIs, and ``within_ci95_half`` to compare the periods."""
    stack = np.stack([betas[p] for p in const.TOKEN_KERNEL_PERIODS], axis=1)
    n_ep = int(np.sum(res["n_epoch_excluded"]))
    rows: list[pd.DataFrame] = []
    for t_i, target in enumerate(targets):
        vals = stack[..., t_i]
        half = within_participant_ci95(vals)
        for p_i, period in enumerate(const.TOKEN_KERNEL_PERIODS):
            head = {
                **prefix,
                target_col: target,
                "period": period,
                "mean_n_events": float(np.mean(res["n_events"][period])),
                "n_epoch_excluded": n_ep,
                "n_correction_excluded": int(np.sum(res["n_correction_excluded"][period])),
            }
            curve = curve_table(vals[:, p_i], lags, head, "mean_beta")
            rows.append(
                curve.rename(columns={"time_s": "lag_s"}).assign(within_ci95_half=half[p_i])
            )
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _scalar_drop_frame(
    betas: Mapping[str, np.ndarray],
    res: Mapping[str, Any],
    drop_mask: np.ndarray,
    targets: Sequence[Any],
    prefix: Mapping[str, Any],
    *,
    target_col: str = "target",
) -> tuple[pd.DataFrame, np.ndarray]:
    """0-0.5 s mean ``pre_minus_post_premove`` scalar summary table and participant array."""
    n_ep = int(np.sum(res["n_epoch_excluded"]))
    n_corr = int(
        np.sum(res["n_correction_excluded"]["pre"])
        + np.sum(res["n_correction_excluded"]["post_premove"])
    )
    w0 = const.TOKEN_KERNEL_DROP_WINDOW_S[0]
    w1 = const.TOKEN_KERNEL_DROP_WINDOW_S[1]
    drop_val = finite_mean((betas["pre"] - betas["post_premove"])[:, drop_mask, :], axis=1)
    head = {
        **prefix,
        "period": "",
        "contrast": "pre_minus_post_premove",
        "window_start_s": w0,
        "window_end_s": w1,
    }
    scalar = one_sample_table(drop_val, targets, head, "mean_beta", target_col).assign(
        n_epoch_excluded=n_ep, n_correction_excluded=n_corr
    )
    return scalar, drop_val


def _token_response_rows(
    betas: Mapping[str, np.ndarray],
    lags: np.ndarray,
    targets: Sequence[str],
    prefix: Mapping[str, Any],
) -> pd.DataFrame:
    """Mean token slope over ``TOKEN_RESPONSE_WINDOW_S`` in each period, and before minus after."""
    window = window_mask(lags, const.TOKEN_RESPONSE_WINDOW_S, tol=const.WINDOW_TOL_S)
    return pd.concat(
        [
            one_sample_table(
                finite_mean(_period_contrasts(betas)[name][:, window], axis=1),
                targets,
                {**prefix, "period_or_contrast": name},
                "mean_beta",
                "target",
            )
            for name in const.TOKEN_RESPONSE_COLUMNS
        ],
        ignore_index=True,
    )


def _participant_drop_rows(
    subjects: Sequence[str],
    band: str,
    representation: str,
    targets: Sequence[str],
    drop_arr: np.ndarray,
    res: Mapping[str, Any],
) -> pd.DataFrame:
    """Per-participant 0-0.5 s ``pre - post_premove`` kernel drop rows."""
    w0 = const.TOKEN_KERNEL_DROP_WINDOW_S[0]
    w1 = const.TOKEN_KERNEL_DROP_WINDOW_S[1]
    n_sub = drop_arr.shape[0]
    n_tgt = drop_arr.shape[1]
    return pd.DataFrame(
        {
            "subject": np.repeat(subjects, n_tgt),
            "band": band,
            "representation": representation,
            "target": np.tile(list(targets), n_sub),
            "value": drop_arr.ravel(),
            "n_pre": np.repeat(np.asarray(res["n_events"]["pre"], dtype=int), n_tgt),
            "n_post": np.repeat(np.asarray(res["n_events"]["post_premove"], dtype=int), n_tgt),
            "window_start_s": w0,
            "window_end_s": w1,
        }
    )


def _pc_choice_evidence_rows(
    band: str,
    comps: Sequence[int],
    coeff_betas: Mapping[str, Mapping[str, np.ndarray]],
    drop_mask: np.ndarray,
) -> list[dict[str, Any]]:
    """0-0.5 s participant means, 95%/90% CIs, and D/R ratios for focal and lead coefficients."""
    w0 = const.TOKEN_KERNEL_DROP_WINDOW_S[0]
    w1 = const.TOKEN_KERNEL_DROP_WINDOW_S[1]
    rows: list[dict[str, Any]] = []
    for coeff_name in const.CHOICE_EVIDENCE_COEFFICIENTS:
        by_period = coeff_betas.get(coeff_name)
        if by_period is None:
            continue
        period_stats: dict[str, dict[str, np.ndarray]] = {}
        period_ci90: dict[str, dict[str, np.ndarray]] = {}
        for period in const.CHOICE_EVIDENCE_PERIODS:
            vals = finite_mean(by_period[period][:, drop_mask, :], axis=1)
            period_stats[period] = one_sample_array_statistics(vals, coverage=0.95)
            period_ci90[period] = one_sample_array_statistics(
                vals, coverage=const.CHOICE_EVIDENCE_EQ_COVERAGE
            )
        pre_abs = np.abs(period_stats["pre"]["mean"])
        for c_i, comp in enumerate(comps):
            ref = float(pre_abs[c_i])
            for period in const.CHOICE_EVIDENCE_PERIODS:
                st95 = period_stats[period]
                st90 = period_ci90[period]
                lo90 = float(st90["ci95_low"][c_i])
                hi90 = float(st90["ci95_high"][c_i])
                d_over_r = np.nan
                if period != "pre" and np.isfinite(lo90) and np.isfinite(hi90) and ref > 0.0:
                    d_over_r = float(max(abs(lo90), abs(hi90)) / ref)
                rows.append(
                    {
                        "band": band,
                        "component": int(comp),
                        "coefficient": coeff_name,
                        "period": period,
                        "n_subjects": int(st95["n_subjects"][c_i]),
                        "mean": float(st95["mean"][c_i]),
                        "ci95_low": float(st95["ci95_low"][c_i]),
                        "ci95_high": float(st95["ci95_high"][c_i]),
                        "ci90_low": lo90,
                        "ci90_high": hi90,
                        "d_over_r": d_over_r,
                        "window_start_s": w0,
                        "window_end_s": w1,
                    }
                )
    return rows


def _pc_token_response_tables(
    pc_by_band: Mapping[str, Mapping[str, Any]], lags: np.ndarray, inputs: KernelInputs
) -> dict[str, pd.DataFrame]:
    """Token slope in Slow blocks before estimated commitment and after the press.

    Curves with Student-t 95% CIs; each participant's mean over
    ``TOKEN_RESPONSE_WINDOW_S``; and the group mean of each period and of their paired difference.
    """
    window = window_mask(lags, const.TOKEN_RESPONSE_WINDOW_S, tol=const.WINDOW_TOL_S)
    before, after = const.TOKEN_RESPONSE_PERIODS
    curves: list[pd.DataFrame] = []
    participants: list[pd.DataFrame] = []
    tests: list[dict[str, Any]] = []
    for band, comps in inputs.replicated.items():
        if band not in pc_by_band:
            continue
        for comp in map(int, comps):
            head = {"band": band, "component": comp}
            sign = inputs.display_signs.get((band, comp), 1.0)
            betas = {
                p: sign * pc_by_band[band]["betas"][p][..., comp - 1]
                for p in const.TOKEN_RESPONSE_PERIODS
            }
            curves += [
                curve_table(values, lags, {**head, "period": period}, "mean_beta").rename(
                    columns={"time_s": "lag_s"}
                )
                for period, values in betas.items()
            ]
            means = {p: finite_mean(values[:, window], axis=1) for p, values in betas.items()}
            participants.append(pd.DataFrame({**head, "subject": inputs.subjects, **means}))
            for name, arms in (
                (before, (means[before],)),
                (after, (means[after],)),
                (f"{before}_minus_{after}", (means[before], means[after])),
            ):
                row = subject_summary_row(*arms, mean_key="mean", include_q_fdr=False)
                tests.append({**head, "period_or_contrast": name, **row})
    return {
        "pc_token_response_curves": pd.concat(curves, ignore_index=True),
        "pc_token_response_participants": pd.concat(participants, ignore_index=True),
        "pc_token_response_tests": pd.DataFrame(tests),
    }


def _pc_kernel_outputs(
    pc_by_band: Mapping[str, Mapping[str, Any]],
    lags: np.ndarray,
    drop_mask: np.ndarray,
    inputs: KernelInputs,
    cluster_kw: Mapping[str, Any],
) -> dict[str, Any]:
    """Replicated component clusters, curves, drops, and choice-vs-evidence N1/N2 rows."""
    cl_rows: list[dict[str, Any]] = []
    curves: list[pd.DataFrame] = []
    scalars: list[pd.DataFrame] = []
    ce_rows: list[dict[str, Any]] = []
    for band, comps in inputs.replicated.items():
        if not comps or band not in pc_by_band:
            continue
        res = pc_by_band[band]
        idx = [c - 1 for c in comps]
        int_comps = [int(c) for c in comps]
        signs = np.array([inputs.display_signs.get((band, c), 1.0) for c in comps], dtype=float)
        betas = {p: res["betas"][p][..., idx] * signs for p in const.TOKEN_KERNEL_PERIODS}
        contrasts = _period_contrasts(betas)
        prefix = {"band": band, "representation": "pc"}
        for c_i, comp in enumerate(int_comps):
            for cname, arr in contrasts.items():
                head = {"band": band, "component": comp, "contrast": cname}
                cl_rows += cluster_rows(arr[..., c_i], lags, head, **cluster_kw)
        curves.append(
            _period_curves(betas, res, lags, int_comps, prefix, target_col="component").assign(
                contrast=""
            )
        )
        sc_df, _ = _scalar_drop_frame(
            betas, res, drop_mask, int_comps, prefix, target_col="component"
        )
        scalars.append(sc_df)
        coeff_betas: dict[str, Mapping[str, np.ndarray]] = {"focal": betas}
        if "lead_betas" in res:
            coeff_betas["lead"] = {
                p: res["lead_betas"][p][..., idx] * signs for p in const.TOKEN_KERNEL_PERIODS
            }
        ce_rows += _pc_choice_evidence_rows(band, int_comps, coeff_betas, drop_mask)
    pc_clusters = (
        adjust_p(
            pd.DataFrame(cl_rows).rename(columns={"mean_diff": "mean_beta"}),
            ["contrast"],
            ["band", "component"],
            p_col="p_cluster",
        )
        if cl_rows
        else pd.DataFrame()
    )
    return {
        "pc_clusters": pc_clusters,
        "curves": curves,
        "scalars": scalars,
        "choice_evidence": pd.DataFrame(ce_rows),
    }


def _band_kernel_outputs(
    band: str,
    res: Mapping[str, Any],
    lags: np.ndarray,
    drop_mask: np.ndarray,
    inputs: KernelInputs,
    rois: Mapping[str, np.ndarray],
    cluster_kw: Mapping[str, Any],
) -> dict[str, list[Any]]:
    """Regional and paired clusters, ROI curves, mean responses, and participant drops."""
    b_360 = res["betas"]
    b_180 = {p: pair_difference(arr, axis=-1) for p, arr in b_360.items()}
    b_roi = {p: roi_means(arr, rois) for p, arr in b_180.items()}
    roi_names = list(rois)
    spatial_specs = (
        ("region_360", inputs.sources, inputs.adj_360, b_360),
        ("pair_180", inputs.stems, inputs.adj_180, b_180),
    )
    reg_clusters: list[dict[str, Any]] = []
    scalars: list[pd.DataFrame] = []
    drops: list[pd.DataFrame] = []
    for rep, labels, adj, betas in spatial_specs:
        prefix = {"band": band, "representation": rep}
        for cname, arr in _period_contrasts(betas).items():
            reg_clusters += cluster_rows(
                arr,
                lags,
                {**prefix, "contrast": cname},
                adjacency=adj,
                space_labels=labels,
                **cluster_kw,
            )
        sc_df, drop_val = _scalar_drop_frame(betas, res, drop_mask, labels, prefix)
        scalars.append(sc_df)
        drops.append(_participant_drop_rows(inputs.subjects, band, rep, labels, drop_val, res))
    roi_prefix = {"band": band, "representation": "roi_pair"}
    curves = [_period_curves(b_roi, res, lags, roi_names, roi_prefix).assign(contrast="")]
    # The curve of the difference between the periods, next to the curves of the periods.
    name = const.TOKEN_RESPONSE_COLUMNS[-1]
    head = {**roi_prefix, "period": name, "contrast": ""}
    difference = _period_contrasts(b_roi)[name]
    curves += [
        curve_table(difference[..., i], lags, {**head, "target": roi}, "mean_beta").rename(
            columns={"time_s": "lag_s"}
        )
        for i, roi in enumerate(roi_names)
    ]
    response = [
        _token_response_rows(b_roi, lags, roi_names, roi_prefix),
        _token_response_rows(
            b_180, lags, inputs.stems, {**roi_prefix, "representation": "pair_180"}
        ),
    ]
    sc_roi, roi_drop = _scalar_drop_frame(b_roi, res, drop_mask, roi_names, roi_prefix)
    scalars.append(sc_roi)
    drops.append(
        _participant_drop_rows(inputs.subjects, band, "roi_pair", roi_names, roi_drop, res)
    )
    return {
        "clusters": reg_clusters,
        "curves": curves,
        "scalars": scalars,
        "drops": drops,
        "response": response,
    }


def token_kernel_tables(
    by_band: Mapping[str, Mapping[str, Any]],
    sentinel_res: Mapping[str, Any],
    lags: np.ndarray,
    inputs: KernelInputs,
    *,
    pc_by_band: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, pd.DataFrame]:
    """Group token-sensitivity kernel clusters, summaries, drops, sentinels, and N1/N2."""
    cluster_kw = {
        "seed_seq": np.random.SeedSequence(inputs.seed),
        "n_jobs": inputs.n_jobs,
        "n_permutations": inputs.n_permutations,
    }
    drop_mask = window_mask(lags, const.TOKEN_KERNEL_DROP_WINDOW_S, tol=const.WINDOW_TOL_S)
    rois = {
        name: cols
        for name, cols in roi_columns(inputs.stems, const.REGIONAL_ROI_STEMS).items()
        if cols.size
    }
    reg_clusters: list[dict[str, Any]] = []
    curves: list[pd.DataFrame] = []
    scalars: list[pd.DataFrame] = []
    drops: list[pd.DataFrame] = []
    regional_response: list[pd.DataFrame] = []
    for band, res in by_band.items():
        part = _band_kernel_outputs(band, res, lags, drop_mask, inputs, rois, cluster_kw)
        reg_clusters += part["clusters"]
        curves += part["curves"]
        scalars += part["scalars"]
        drops += part["drops"]
        regional_response += part["response"]

    pc_clusters = pd.DataFrame()
    ce_tests = pd.DataFrame()
    response: dict[str, pd.DataFrame] = {}
    if pc_by_band and inputs.replicated:
        pc_out = _pc_kernel_outputs(pc_by_band, lags, drop_mask, inputs, cluster_kw)
        pc_clusters = pc_out["pc_clusters"]
        ce_tests = pc_out["choice_evidence"]
        response = _pc_token_response_tables(pc_by_band, lags, inputs)
        curves.extend(pc_out["curves"])
        scalars.extend(pc_out["scalars"])

    clusters_df = adjust_p(
        pd.DataFrame(reg_clusters).rename(columns={"mean_diff": "mean_beta"}),
        ["representation", "contrast"],
        ["band"],
        p_col="p_cluster",
    )
    scalars_df = pd.concat(scalars, ignore_index=True)
    spatial = scalars_df["representation"].isin(("region_360", "pair_180"))
    sp_df = adjust_p(scalars_df.loc[spatial], ["band", "representation"])
    drop_cl = clusters_df.loc[clusters_df["contrast"].eq("pre_minus_post_premove")]
    sp_df = attach_cluster_p(sp_df, drop_cl, "target", ["band", "representation"])
    non_sp = adjust_p(scalars_df.loc[~spatial], ["representation"])
    summary_df = pd.concat([*curves, sp_df, non_sp], ignore_index=True)
    if "component" in summary_df:
        summary_df["component"] = summary_df["component"].astype("Int64")
    if "target" in summary_df:
        summary_df["target"] = summary_df["target"].fillna("")
    sentinel_df = _period_curves(
        sentinel_res["betas"],
        sentinel_res,
        lags,
        const.SENTINEL_NAMES,
        {"stream": inputs.stream},
        target_col="sentinel",
    )
    return {
        "regional_kernels_clusters": clusters_df,
        "pc_kernels_clusters": pc_clusters,
        "regional_kernels_summary": summary_df,
        "regional_token_response": adjust_p(
            pd.concat(regional_response, ignore_index=True),
            ["representation", "period_or_contrast"],
        ),
        "participant_kernel_drop": pd.concat(drops, ignore_index=True),
        "sentinel_kernels": sentinel_df,
        "pc_choice_evidence_tests": ce_tests,
        **response,
    }


__all__ = [
    "KernelInputs",
    "prepare_eye_covariates",
    "prepare_token_events",
    "subject_token_kernels",
    "subtract_press_mean",
    "token_kernel_tables",
]
