"""Commitment-locked vs press-locked timing lag regression across components."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from coco_pipe.dim_reduction import window_mask
import numpy as np
import pandas as pd
from scipy.stats import zscore

from meg_tokens.analysis.trials import shift_time_window
from meg_tokens.behavior.math.inference import adjust_p, ols_slope_summary
from meg_tokens.core import constants as const
from meg_tokens.io import index_by_name
from meg_tokens.meg.band_power import decimate_complete


def hand_motor_baselines_s(trials: pd.DataFrame) -> np.ndarray:
    """Participant right-hand and left-hand motor baselines in seconds: shape ``(2,)``."""
    out = np.full(len(const.COMMITMENT_TIMING_HANDS), np.nan, dtype=float)
    for idx, hand in enumerate(const.COMMITMENT_TIMING_HANDS):
        code = const.SIDE_CODE_BY_LABEL[hand]
        vals = pd.to_numeric(
            trials.loc[trials["choice_side"].eq(code), "motor_baseline_ms"], errors="coerce"
        ).dropna()
        if not vals.empty:
            out[idx] = float(vals.iloc[0]) / 1000.0
    return out


def pc_timing_curves(
    projections: Mapping[str, Mapping[str, Mapping[str, Any]]],
    bands: Sequence[str],
    locks: Sequence[str],
    *,
    shift_s: float = 0.0,
) -> dict[tuple[str, str], np.ndarray]:
    """Decimated Fast/Slow-balanced Step 2 component curves by hand: ``(N, 2, T, K)``."""
    out: dict[tuple[str, str], np.ndarray] = {}
    for lock in locks:
        if lock not in projections:
            continue
        for band in bands:
            if band not in projections[lock]:
                continue
            entry = projections[lock][band]
            scores = entry["fit_scores"]
            f_idx = index_by_name(entry["fit_names"])
            hand_curves = np.stack(
                [
                    0.5 * (scores[:, f_idx[f"fast-{hand}"]] + scores[:, f_idx[f"slow-{hand}"]])
                    for hand in const.COMMITMENT_TIMING_HANDS
                ],
                axis=1,
            )
            dec = decimate_complete(hand_curves, axis=2, item_axes=(0, 1))[0].astype(np.float32)
            _, keep = shift_time_window(
                entry["times"],
                shift_s if lock == "decision" else 0.0,
                decimate_factor=const.LATERALIZATION_DECIMATE_FACTOR,
            )
            out[band, lock] = dec[:, :, keep, :]
    return out


def leave_one_out_lag(curves: np.ndarray, times: np.ndarray) -> dict[str, np.ndarray]:
    """Lag of each participant's curve against the mean curve of the other participants.

    ``curves`` is ``(n_subjects, n_times, n_targets)`` and ``times`` covers
    ``COMMITMENT_TIMING_WINDOW_S`` extended by ``COMMITMENT_TIMING_MAX_LAG_S`` on both sides. The
    lag maximises the Pearson correlation and is positive when the participant is later than the
    others. Outputs are ``(n_subjects, n_targets)``; ``valid`` marks a single largest correlation
    that is not at the shortest or longest lag.
    """
    curves = np.asarray(curves, dtype=float)
    step = np.median(np.diff(times))
    max_steps = round(const.COMMITMENT_TIMING_MAX_LAG_S / step)
    offsets = np.arange(-max_steps, max_steps + 1)
    window = const.COMMITMENT_TIMING_WINDOW_S
    samples = np.flatnonzero(window_mask(times, window, tol=const.WINDOW_TOL_S))
    in_window = curves[:, samples]
    complete = np.isfinite(in_window).all(axis=1, keepdims=True)
    in_window = np.where(complete, in_window, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        others = (in_window.sum(axis=0) - in_window) / (complete.sum(axis=0) - complete)
        template = zscore(others, axis=1)
        r = np.stack(
            [(zscore(curves[:, samples + k], axis=1) * template).mean(axis=1) for k in offsets]
        )
    peak = np.fmax.reduce(r, axis=0)
    at_peak = r >= peak - 1e-12
    has_peak = np.isfinite(peak)
    tied = at_peak.sum(axis=0) > 1
    at_edge = at_peak[0] | at_peak[-1]
    lags = np.round(offsets * step, 6)[at_peak.argmax(axis=0)]
    return {
        "lags": np.where(has_peak, lags, np.nan),
        "peak_correlation": peak,
        "valid": has_peak & ~tied & ~at_edge,
        "at_edge": at_edge,
        "tied": tied,
    }


def _lag_diagnostics(res: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Per-target median peak correlation and counts of valid, edge and tied lags."""
    peak_r = res["peak_correlation"]
    has_peak = np.isfinite(peak_r).any(axis=0)
    median_r = np.full(peak_r.shape[1], np.nan)
    median_r[has_peak] = np.nanmedian(peak_r[:, has_peak], axis=0)
    return {
        "median_peak_correlation": median_r,
        "n_valid": res["valid"].sum(axis=0),
        "n_edge": res["at_edge"].sum(axis=0),
        "n_tied": res["tied"].sum(axis=0),
    }


def _slope_rows(
    x: np.ndarray,
    lags: np.ndarray,
    diag: Mapping[str, np.ndarray],
    reliable: np.ndarray,
    components: Sequence[int],
    prefix: Mapping[str, Any],
    null_slope: float,
) -> list[dict[str, Any]]:
    """OLS slope of the lags on ``x`` per component; an unreliable one keeps only its counts."""
    rows: list[dict[str, Any]] = []
    for u, component in enumerate(components):
        ok = np.isfinite(x) & np.isfinite(lags[:, u])
        used = ok & reliable[u]
        rows.append(
            {
                **prefix,
                "component": component,
                **ols_slope_summary(x[used], lags[used, u], null_slope=null_slope),
                "n_subjects": int(ok.sum()),
                "mean_baseline_s": x[ok].mean() if ok.any() else np.nan,
                "mean_lag_s": lags[ok, u].mean() if ok.any() else np.nan,
                **{key: values[u] for key, values in diag.items()},
                "reliable": bool(reliable[u]),
                "window_start_s": const.COMMITMENT_TIMING_WINDOW_S[0],
                "window_end_s": const.COMMITMENT_TIMING_WINDOW_S[1],
            }
        )
    return rows


def _enter_reliability(
    saved: Mapping[tuple[str, int, str], bool] | None, band: str, components: Sequence[int]
) -> dict[str, np.ndarray]:
    """Press-lock reliability of each component per hand, from the analysis without a shift."""
    if saved is None:
        raise ValueError(f"No press-lock reliability at shift 0 for {band} components.")
    hands = const.COMMITMENT_TIMING_HANDS
    missing = [(band, c, h) for h in hands for c in components if (band, c, h) not in saved]
    if missing:
        raise KeyError(f"Shift-0 reliability table lacks components {missing[:3]}.")
    return {h: np.array([saved[band, c, h] for c in components], dtype=bool) for h in hands}


def commitment_timing_table(
    pc_curves: Mapping[tuple[str, str], np.ndarray],
    times: Mapping[str, np.ndarray],
    baselines_s: np.ndarray,
    replicated: Mapping[str, Sequence[int]],
    display_signs: Mapping[tuple[str, int], float],
    *,
    min_valid: int = const.COMMITMENT_TIMING_MIN_VALID,
    min_median_r: float = const.COMMITMENT_TIMING_MIN_MEDIAN_R,
    enter_reliability: Mapping[tuple[str, int, str], bool] | None = None,
) -> pd.DataFrame:
    """Slope of each component's lag on the motor baseline, per hand and Right minus Left.

    ``pc_curves`` maps (band, lock) to ``(n_subjects, 2, n_times, n_components)`` curves. The
    press-lock lags decide which components are reliable; without a press lock (shifted
    commitment), ``enter_reliability`` holds that decision by (band, component, hand). ``q_fdr``
    corrects the press-lock slopes of each hand and null slope over components.
    """
    right, left = const.COMMITMENT_TIMING_HANDS
    primary = const.COMMITMENT_TIMING_PRIMARY_LOCK
    rows: list[dict[str, Any]] = []
    for band, components in replicated.items():
        locks = [lock for lock in const.COMMITMENT_TIMING_LOCKS if (band, lock) in pc_curves]
        if not components or not locks:
            continue
        signs = np.array([display_signs.get((band, c), 1.0) for c in components])
        lags, diags = {}, {}
        for lock in locks:
            curves = pc_curves[band, lock][..., [c - 1 for c in components]] * signs
            for h_i, hand in enumerate(const.COMMITMENT_TIMING_HANDS):
                lags[lock, hand] = leave_one_out_lag(curves[:, h_i], times[lock])
                diags[lock, hand] = _lag_diagnostics(lags[lock, hand])
        if primary in locks:
            reliable = {
                hand: (diags[primary, hand]["n_valid"] >= min_valid)
                & (diags[primary, hand]["median_peak_correlation"] >= min_median_r)
                for hand in const.COMMITMENT_TIMING_HANDS
            }
        else:
            reliable = _enter_reliability(enter_reliability, band, components)
        for lock in locks:
            prefix = {"band": band, "lock": lock}
            for h_i, hand in enumerate(const.COMMITMENT_TIMING_HANDS):
                res = lags[lock, hand]
                valid_lags = np.where(res["valid"], res["lags"], np.nan)
                for null_slope in const.COMMITMENT_TIMING_NULL_SLOPES[lock]:
                    rows += _slope_rows(
                        baselines_s[:, h_i],
                        valid_lags,
                        diags[lock, hand],
                        reliable[hand],
                        components,
                        {**prefix, "hand": hand},
                        null_slope,
                    )
            res_r, res_l = lags[lock, right], lags[lock, left]
            both = res_r["valid"] & res_l["valid"]
            diff_diag = {
                "median_peak_correlation": np.minimum(
                    *(diags[lock, hand]["median_peak_correlation"] for hand in (right, left))
                ),
                "n_valid": both.sum(axis=0),
                "n_edge": (res_r["at_edge"] | res_l["at_edge"]).sum(axis=0),
                "n_tied": (res_r["tied"] | res_l["tied"]).sum(axis=0),
            }
            rows += _slope_rows(
                baselines_s[:, 0] - baselines_s[:, 1],
                np.where(both, res_r["lags"] - res_l["lags"], np.nan),
                diff_diag,
                reliable[right] & reliable[left],
                components,
                {**prefix, "hand": "right_minus_left"},
                0.0,
            )
    if not rows:
        return pd.DataFrame()
    table = pd.DataFrame(rows)
    tested = table["lock"].eq(primary) & table["hand"].ne("right_minus_left")
    parts = [table.loc[~tested].assign(q_fdr=np.nan)]
    if tested.any():
        parts.insert(0, adjust_p(table.loc[tested], ["hand", "null_slope"]))
    return pd.concat(parts, ignore_index=True)


__all__ = [
    "commitment_timing_table",
    "hand_motor_baselines_s",
    "leave_one_out_lag",
    "pc_timing_curves",
]
