"""Post-error pretrial power, local-control pairs, previous-hand carryover, and choice model."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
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
import statsmodels.api as sm

from meg_tokens.analysis.lateralization import (
    cluster_rows,
    one_sample_table,
    pair_difference,
    roi_columns,
    roi_means,
)
from meg_tokens.analysis.state_space_regional import rois_360
from meg_tokens.behavior.analyses.sequential import ordered_task_runs
from meg_tokens.behavior.math.inference import (
    finite_mean,
    ols_beta,
    one_sample_statistics,
    root_mean_square,
)
from meg_tokens.behavior.math.probability import TOTAL_TOKENS
from meg_tokens.behavior.math.regression import firth_logistic
from meg_tokens.behavior.schema import parse_token_directions
from meg_tokens.core import constants as const
from meg_tokens.io import index_by_name


@dataclass(frozen=True)
class PretrialInputs:
    """Shared spatial metadata and settings for pretrial-history group summaries."""

    sources: Sequence[str]
    stems: Sequence[str]
    adj_360: Any
    adj_180: Any
    windows: Sequence[tuple[float, float]]
    replicated: Mapping[str, Sequence[int]] = field(default_factory=dict)
    display_signs: Mapping[tuple[str, int], float] = field(default_factory=dict)
    seed: int = const.PRETRIAL_HISTORY_SEED
    n_permutations: int = const.CLUSTER_N_PERMUTATIONS
    n_jobs: int = 1


def _standardize(values: np.ndarray) -> np.ndarray:
    """Standardize finite entries to zero mean and unit SD (zeros when spread is zero)."""
    arr = np.asarray(values, dtype=float)
    ok = np.isfinite(arr)
    if ok.sum() < 2:
        return np.zeros_like(arr)
    sd = float(np.std(arr[ok], ddof=0))
    if sd <= 0.0:
        return np.zeros_like(arr)
    return np.where(ok, (arr - float(np.mean(arr[ok]))) / sd, np.nan)


def _class_indicators(codes: np.ndarray) -> np.ndarray:
    """Indicator columns for trial classes 1..3 (0 = unclassified reference)."""
    return np.column_stack([(codes == code).astype(float) for code in const.PRETRIAL_TRIAL_CLASSES])


def _run_indicators(conditions: pd.Series, runs: pd.Series) -> np.ndarray:
    """Indicator columns for ``(condition, run)`` pairs minus the first (absorbs speed and run)."""
    pairs = list(zip(conditions.astype(str), pd.to_numeric(runs, errors="coerce"), strict=True))
    unique = list(dict.fromkeys(pairs))
    if len(unique) <= 1:
        return np.empty((len(pairs), 0), dtype=float)
    return np.column_stack([[1.0 if p == key else 0.0 for p in pairs] for key in unique[1:]])


def _majority_token_right(directions: Sequence[Any]) -> np.ndarray:
    """``+1`` when more than half of the 15 tokens go right, ``-1`` left, ``NaN`` if incomplete."""
    out = np.full(len(directions), np.nan, dtype=float)
    for idx, val in enumerate(directions):
        if pd.isna(val):
            continue
        parsed = parse_token_directions(str(val))
        if len(parsed) == TOTAL_TOKENS:
            out[idx] = 1.0 if sum(d == 1 for d in parsed) > TOTAL_TOKENS // 2 else -1.0
    return out


def _ols_intercept(y: np.ndarray, x: np.ndarray | None = None) -> np.ndarray:
    """Statsmodels OLS intercept of ``y`` ``(n, K)`` adjusted for non-constant columns of ``x``."""
    arr = np.asarray(y, dtype=float)
    ok = np.isfinite(arr).all(axis=1)
    x_cols = np.empty((len(arr), 0), dtype=float)
    if x is not None:
        x_arr = np.asarray(x, dtype=float)
        ok &= np.isfinite(x_arr).all(axis=1)
        if ok.any():
            keep = [j for j in range(x_arr.shape[1]) if np.ptp(x_arr[ok, j]) > 0.0]
            x_cols = x_arr[:, keep]
    n_ok = int(ok.sum())
    if n_ok <= x_cols.shape[1] + 1:
        return np.full(arr.shape[1], np.nan, dtype=float)
    exog = np.column_stack([np.ones(n_ok, dtype=float), x_cols[ok]])
    if np.linalg.matrix_rank(exog) < exog.shape[1]:
        return np.full(arr.shape[1], np.nan, dtype=float)
    return np.asarray(sm.OLS(arr[ok], exog).fit().params[0], dtype=float)


def _full_rank_nuisance(core: np.ndarray, nuisance: np.ndarray) -> np.ndarray:
    """Keep linearly independent nuisance columns after ``core`` for Firth logistic regression."""
    design = core.copy()
    rank = int(np.linalg.matrix_rank(design))
    for j in range(nuisance.shape[1]):
        col = nuisance[:, j : j + 1]
        if np.ptp(col) == 0.0:
            continue
        cand = np.hstack([design, col])
        cand_rank = int(np.linalg.matrix_rank(cand))
        if cand_rank > rank:
            design = cand
            rank = cand_rank
    return design


def _fit_firth_choice(
    m1_lr: np.ndarray,
    history: Mapping[str, Any],
    eye_rms: np.ndarray,
    heog_mean: np.ndarray,
    subset: str,
) -> dict[str, Any]:
    """Fit M1/S1 beta Left-Right Firth logistic model for upcoming Right choice."""
    rows = history["firth_rows"]
    sub_mask = history["firth_ambiguous"] if subset == "ambiguous" else np.ones(rows.size, bool)
    power = m1_lr[rows]
    base_covs = history["firth_covs"]
    eye = np.column_stack([eye_rms[rows], heog_mean[rows]])
    ok = (
        sub_mask
        & np.isfinite(power)
        & np.isfinite(base_covs).all(axis=1)
        & np.isfinite(eye).all(axis=1)
    )
    y = history["firth_choice_right"][ok]
    n_ok = int(ok.sum())
    if n_ok < const.PRETRIAL_CHOICE_MIN_TRIALS or y.sum() in (0.0, float(n_ok)):
        return {"beta": np.nan, "n_trials": n_ok, "converged": False}
    sd = float(np.std(power[ok], ddof=0))
    if sd <= 0.0:
        return {"beta": np.nan, "n_trials": n_ok, "converged": False}
    z_pow = (power[ok] - float(np.mean(power[ok]))) / sd
    core = np.column_stack([np.ones(n_ok, dtype=float), z_pow])
    if np.linalg.matrix_rank(core) < 2:
        return {"beta": np.nan, "n_trials": n_ok, "converged": False}
    z_eye = np.column_stack([_standardize(eye[ok, j]) for j in range(eye.shape[1])])
    design = _full_rank_nuisance(core, np.column_stack([base_covs[ok], z_eye]))
    res = firth_logistic(design, y)
    converged = bool(res["converged"])
    beta = float(res["params"][1]) if converged else np.nan
    return {"beta": beta, "n_trials": n_ok, "converged": converged}


def _local_control_triplets(
    ordered: pd.DataFrame,
    prev_ok: pd.Series,
    next_ok: pd.Series,
    meg_pos: Mapping[str, int],
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Build E-1 and E+1 MEG row pairs for valid E-2..E+1 triplets and count exclusions."""
    grouped = ordered.groupby(["subject", "condition", "run"], sort=False)
    pos = ordered["run_trial_index"].astype(float)
    prev2_ok = (pos - grouped["run_trial_index"].shift(2).astype(float)).abs().eq(2)
    prev_id = grouped["trial_id"].shift(1).where(prev_ok)
    next_id = grouped["trial_id"].shift(-1).where(next_ok)
    prev2_cor = grouped["is_correct"].shift(2).where(prev2_ok)
    prev2_side = grouped["side"].shift(2).where(prev2_ok)
    prev2_dt = grouped["dt"].shift(2).where(prev2_ok)
    valid_err = (
        ordered["is_correct"].eq(False).fillna(False)
        & ordered["side"].isin((1, 2))
        & np.isfinite(ordered["dt"])
        & ordered["dt"].gt(0)
    )
    cand = valid_err & prev_ok & next_ok
    run_start = cand & ordered["run_trial_index"].le(2)
    e2_err = cand & prev2_ok & prev2_cor.eq(False).fillna(False)
    e2_valid = (
        cand
        & prev2_ok
        & prev2_cor.eq(True).fillna(False)
        & prev2_side.isin((1, 2))
        & np.isfinite(prev2_dt)
        & prev2_dt.gt(0)
    )
    e2_invalid = cand & (~run_start) & (~e2_err) & (~e2_valid)
    prev_meg = prev_id.loc[e2_valid].astype(str).map(meg_pos)
    next_meg = next_id.loc[e2_valid].astype(str).map(meg_pos)
    both_in_meg = prev_meg.notna() & next_meg.notna()
    counts = {
        "local_candidates": int(cand.sum()),
        "local_run_start": int(run_start.sum()),
        "local_e2_error": int(e2_err.sum()),
        "local_e2_invalid": int(e2_invalid.sum()),
        "local_retained": int(e2_valid.sum()),
        "local_meg_usable": int(both_in_meg.sum()),
    }
    return (
        prev_meg.loc[both_in_meg].to_numpy(dtype=int),
        next_meg.loc[both_in_meg].to_numpy(dtype=int),
        counts,
    )


def _firth_history_design(
    ordered: pd.DataFrame,
    elig_cur: pd.Series,
    prev_ok: pd.Series,
    class_code: pd.Series,
    init_ms: pd.Series,
    meg_idx: pd.Series,
) -> dict[str, Any]:
    """Build trial rows, outcomes, subset mask, and covariates for the Firth choice model."""
    maj_right = _majority_token_right(ordered["token_directions"].tolist())
    firth_mask = (
        elig_cur
        & prev_ok
        & ordered["previous_side"].isin((1, 2))
        & ordered["previous_is_correct"].notna()
        & np.isfinite(maj_right)
    )
    f_df = ordered.loc[firth_mask]
    f_covs = np.column_stack(
        [
            f_df["previous_side"].eq(1).to_numpy(dtype=float),
            f_df["previous_is_correct"].eq(False).to_numpy(dtype=float),
            _class_indicators(class_code.loc[firth_mask].to_numpy(dtype=int)),
            _standardize(init_ms.loc[firth_mask].to_numpy(dtype=float)),
            _run_indicators(f_df["condition"], f_df["run"]),
            maj_right[firth_mask.to_numpy()],
        ]
    )
    return {
        "firth_rows": meg_idx.loc[firth_mask].to_numpy(dtype=int),
        "firth_choice_right": f_df["side"].eq(1).to_numpy(dtype=float),
        "firth_ambiguous": class_code.loc[firth_mask].eq(2).to_numpy(dtype=bool),
        "firth_covs": f_covs,
    }


def prepare_pretrial_history(
    meg_trials: pd.DataFrame, features: pd.DataFrame, subject: str
) -> dict[str, Any]:
    """Build contiguous E-2..E+1 history on full behavioural features before MEG exclusions."""
    sub_feat = features.loc[features["subject"].astype(str).eq(str(subject))]
    ordered = ordered_task_runs(sub_feat).reset_index(drop=True)
    grouped = ordered.groupby(["subject", "condition", "run"], sort=False)
    pos = ordered["run_trial_index"].astype(float)
    prev_ok = (pos - grouped["run_trial_index"].shift(1).astype(float)).abs().eq(1)
    next_ok = (pos - grouped["run_trial_index"].shift(-1).astype(float)).abs().eq(1)

    meg_pos = index_by_name(meg_trials["trial_id"].astype(str))
    meg_idx = ordered["trial_id"].astype(str).map(meg_pos)
    class_code = pd.to_numeric(ordered["trial_class"], errors="coerce")
    prev_class = pd.to_numeric(ordered["previous_trial_class"], errors="coerce")
    init_ms = pd.to_numeric(ordered["initial_time_ms"], errors="coerce")
    elig_cur = (
        meg_idx.notna()
        & ordered["primary_analysis_eligible"].astype(bool)
        & ordered["side"].isin((1, 2))
        & np.isfinite(ordered["dt"])
        & ordered["dt"].gt(0)
        & class_code.isin((0, 1, 2, 3))
        & np.isfinite(init_ms)
    )
    valid_prev = (
        prev_ok
        & ordered["previous_is_correct"].notna()
        & ordered["previous_side"].isin((1, 2))
        & np.isfinite(ordered["previous_dt"])
        & ordered["previous_dt"].gt(0)
        & prev_class.isin((0, 1, 2, 3))
    )
    reg_mask = elig_cur & valid_prev
    reg_df = ordered.loc[reg_mask]
    reg_prev_err = reg_df["previous_is_correct"].eq(False).to_numpy(dtype=float)
    reg_prev_right = reg_df["previous_side"].eq(1).to_numpy(dtype=float)
    reg_z_dt = _standardize(np.log(reg_df["previous_dt"].to_numpy(dtype=float) / 1000.0))
    reg_pclass = _class_indicators(prev_class.loc[reg_mask].to_numpy(dtype=int))
    reg_time = _standardize(init_ms.loc[reg_mask].to_numpy(dtype=float))
    reg_runs = _run_indicators(reg_df["condition"], reg_df["run"])
    post_error_base = np.column_stack(
        [reg_prev_err, reg_z_dt, reg_prev_right, reg_pclass, reg_time, reg_runs]
    )
    prev_hand_base = np.column_stack(
        [reg_prev_right, reg_prev_err, reg_z_dt, reg_pclass, reg_time, reg_runs]
    )
    local_prev, local_next, local_counts = _local_control_triplets(
        ordered, prev_ok, next_ok, meg_pos
    )
    return {
        "reg_rows": meg_idx.loc[reg_mask].to_numpy(dtype=int),
        "post_error_base": post_error_base,
        "prev_hand_base": prev_hand_base,
        "local_prev_rows": local_prev,
        "local_next_rows": local_next,
        **_firth_history_design(ordered, elig_cur, prev_ok, class_code, init_ms, meg_idx),
        "counts": {
            "n_linked": int(reg_mask.sum()),
            "n_post_error": int(reg_prev_err.sum()),
            "n_post_correct": int((1.0 - reg_prev_err).sum()),
            **local_counts,
        },
    }


def subject_pretrial_sentinels(
    sentinels: Mapping[str, np.ndarray],
    history: Mapping[str, Any],
    times: np.ndarray,
    windows: Sequence[tuple[float, float]],
) -> tuple[dict[tuple[float, float], dict[str, np.ndarray]], dict[str, Any]]:
    """Compute pre-go eye covariates and standalone sentinel history effects per window."""
    eye_by_win: dict[tuple[float, float], dict[str, np.ndarray]] = {}
    effects: dict[tuple[tuple[float, float], str], np.ndarray] = {}
    reg_rows = history["reg_rows"]
    prev_rows = history["local_prev_rows"]
    next_rows = history["local_next_rows"]
    for win in windows:
        w_mask = window_mask(times, win, tol=const.WINDOW_TOL_S)
        eye_rms = root_mean_square([sentinels["veog"], sentinels["heog"]], w_mask)
        heog_signed = finite_mean(sentinels["heog"][:, w_mask], axis=1)
        rim = np.column_stack(
            [finite_mean(sentinels[n][:, w_mask], axis=1) for n in const.SENTINEL_RIM_BANDS_HZ]
        )
        y_sent = np.column_stack([eye_rms, rim, heog_signed])
        eye_by_win[win] = {"rms": eye_rms, "heog_signed": heog_signed}
        effects[win, "post_error"] = ols_beta(y_sent[reg_rows], history["post_error_base"])
        effects[win, "prev_hand"] = ols_beta(y_sent[reg_rows], history["prev_hand_base"])
        effects[win, "error_neighbors"] = _ols_intercept(y_sent[next_rows] - y_sent[prev_rows])
    return eye_by_win, {"effects": effects, "counts": history["counts"]}


def subject_pretrial_band(
    raw_db_power: np.ndarray,
    history: Mapping[str, Any],
    eye_by_window: Mapping[tuple[float, float], Mapping[str, np.ndarray]],
    times: np.ndarray,
    windows: Sequence[tuple[float, float]],
    rois_180: Mapping[str, np.ndarray],
    *,
    pca_weights: np.ndarray | None = None,
    pca_col_order: Sequence[int] | None = None,
    fit_choice: bool = False,
) -> dict[str, Any]:
    """One participant and band's eye-adjusted pretrial post-error, carryover, and choice fits."""
    reg_rows = history["reg_rows"]
    prev_rows = history["local_prev_rows"]
    next_rows = history["local_next_rows"]
    out: dict[str, Any] = {"windows": {}, "choice": {}}
    for win in windows:
        w_mask = window_mask(times, win, tol=const.WINDOW_TOL_S)
        y_360 = finite_mean(raw_db_power[:, :, w_mask], axis=2)
        y_180 = pair_difference(y_360, axis=-1)
        eye_rms = eye_by_window[win]["rms"]
        heog_signed = eye_by_window[win]["heog_signed"]
        x_post_error = np.column_stack([history["post_error_base"], eye_rms[reg_rows]])
        x_prev_hand = np.column_stack(
            [history["prev_hand_base"], eye_rms[reg_rows], heog_signed[reg_rows]]
        )
        diff_eye = eye_rms[next_rows] - eye_rms[prev_rows]

        win_out: dict[str, np.ndarray] = {
            "post_error_360": ols_beta(y_360[reg_rows], x_post_error).astype(np.float32),
            "error_neighbors_360": _ols_intercept(
                y_360[next_rows] - y_360[prev_rows], diff_eye
            ).astype(np.float32),
            "prev_hand_180": ols_beta(y_180[reg_rows], x_prev_hand).astype(np.float32),
        }
        if pca_weights is not None and pca_col_order is not None:
            pc_y = project_basis(
                y_360[:, list(pca_col_order)],
                np.asarray(pca_weights, dtype=float),
                np.zeros(len(pca_col_order), dtype=float),
            )
            win_out["post_error_pc"] = ols_beta(pc_y[reg_rows], x_post_error).astype(np.float32)
            win_out["error_neighbors_pc"] = _ols_intercept(
                pc_y[next_rows] - pc_y[prev_rows], diff_eye
            ).astype(np.float32)
        out["windows"][win] = win_out
        if fit_choice and "M1_S1" in rois_180 and rois_180["M1_S1"].size:
            m1_lr = roi_means(y_180, {"M1_S1": rois_180["M1_S1"]})[:, 0]
            out["choice"][win] = {
                subset: _fit_firth_choice(m1_lr, history, eye_rms, heog_signed, subset)
                for subset in const.PRETRIAL_CHOICE_SUBSETS
            }
    return out


def _count_summary(counts_list: Sequence[Mapping[str, int]]) -> dict[str, float]:
    """Group summary of participant linked-trial and local-control triplet counts."""
    if not counts_list:
        return {}
    return {
        "mean_n_linked": float(np.mean([c["n_linked"] for c in counts_list])),
        "mean_n_post_error": float(np.mean([c["n_post_error"] for c in counts_list])),
        "total_local_candidates": int(sum(c["local_candidates"] for c in counts_list)),
        "total_local_run_start": int(sum(c["local_run_start"] for c in counts_list)),
        "total_local_e2_error": int(sum(c["local_e2_error"] for c in counts_list)),
        "total_local_e2_invalid": int(sum(c["local_e2_invalid"] for c in counts_list)),
        "total_local_retained": int(sum(c["local_retained"] for c in counts_list)),
        "total_local_meg_usable": int(sum(c["local_meg_usable"] for c in counts_list)),
    }


def _choice_summary_rows(
    choice_by_win: Mapping[tuple[float, float], Sequence[Mapping[str, Any]]],
    windows: Sequence[tuple[float, float]],
) -> pd.DataFrame:
    """Group Student-t and BH summary of M1/S1 beta Firth choice-carryover log-odds slopes."""
    rows: list[dict[str, Any]] = []
    for win in windows:
        entries = choice_by_win.get(win, ())
        if not entries:
            continue
        for subset in const.PRETRIAL_CHOICE_SUBSETS:
            betas = np.array([e[subset]["beta"] for e in entries], dtype=float)
            n_nonconv = int(sum(not e[subset]["converged"] for e in entries))
            mean_n = float(np.mean([e[subset]["n_trials"] for e in entries]))
            st = one_sample_statistics(betas)
            rows.append(
                {
                    "band": "beta",
                    "representation": "choice_firth",
                    "target": "M1_S1",
                    "contrast": "next_right_choice",
                    "subset": subset,
                    "window_start_s": win[0],
                    "window_end_s": win[1],
                    "n_subjects": st["n_subjects"],
                    "n_nonconverged": n_nonconv,
                    "mean_n_trials": mean_n,
                    "mean_beta": st["mean"],
                    "ci95_low": st["ci95_low"],
                    "ci95_high": st["ci95_high"],
                    "t": st["t"],
                    "p": st["p"],
                    "cohens_dz": st["cohens_dz"],
                }
            )
    if not rows:
        return pd.DataFrame()
    return grouped_p_adjust(pd.DataFrame(rows), ["window_start_s", "window_end_s"], q_col="q_fdr")


def _sentinel_summary_table(
    sentinel_results: Sequence[Mapping[str, Any]],
    windows: Sequence[tuple[float, float]],
    count_cols: Mapping[str, float],
) -> pd.DataFrame:
    """Group standalone sentinel summary across contrasts and pre-go windows."""
    frames: list[pd.DataFrame] = []
    for win in windows:
        w_head = {"window_start_s": win[0], "window_end_s": win[1]}
        for contrast in ("post_error", "error_neighbors", "prev_hand"):
            arr = np.stack([r["effects"][win, contrast] for r in sentinel_results], axis=0)
            head = {"contrast": contrast, **w_head}
            df = one_sample_table(arr, const.PRETRIAL_SENTINEL_NAMES, head, "mean_beta", "sentinel")
            frames.append(df.assign(**count_cols))
    if not frames:
        return pd.DataFrame()
    return grouped_p_adjust(
        pd.concat(frames, ignore_index=True),
        ["contrast", "window_start_s", "window_end_s"],
        q_col="q_fdr",
    )


def _adjust_pretrial_outputs(
    reg_frames: list[pd.DataFrame],
    pc_frames: list[pd.DataFrame],
    hand_frames: list[pd.DataFrame],
    cluster_rows_all: list[dict[str, Any]],
    choice_by_win: Mapping[tuple[float, float], Sequence[Mapping[str, Any]]],
    sentinel_results: Sequence[Mapping[str, Any]],
    count_cols: Mapping[str, float],
    windows: Sequence[tuple[float, float]],
) -> dict[str, pd.DataFrame]:
    """Apply BH families and attach spatial cluster p-values across pretrial-history tables."""
    clusters_df = cluster_p_adjust(
        pd.DataFrame(cluster_rows_all).rename(columns={"mean_diff": "mean_beta"}),
        ["band"],
        ["representation", "contrast", "window_start_s", "window_end_s"],
    )
    reg_df = pd.concat(reg_frames, ignore_index=True)
    is_360 = reg_df["representation"].eq("region_360")
    reg_360 = grouped_p_adjust(
        reg_df.loc[is_360], ["band", "contrast", "window_start_s", "window_end_s"], q_col="q_fdr"
    )
    reg_360 = attach_cluster_p(
        reg_360,
        clusters_df.loc[clusters_df["representation"].eq("region_360")],
        "target",
        ["band", "contrast", "window_start_s", "window_end_s"],
    )
    reg_roi = grouped_p_adjust(
        reg_df.loc[~is_360], ["contrast", "window_start_s", "window_end_s"], q_col="q_fdr"
    ).assign(cluster_p=np.nan, cluster_q_fdr=np.nan)
    regions_out = pd.concat([reg_360, reg_roi], ignore_index=True).assign(**count_cols)
    pcs_out = (
        grouped_p_adjust(
            pd.concat(pc_frames, ignore_index=True),
            ["contrast", "window_start_s", "window_end_s"],
            q_col="q_fdr",
        )
        if pc_frames
        else pd.DataFrame()
    )
    hand_df = pd.concat(hand_frames, ignore_index=True)
    is_180 = hand_df["representation"].eq("pair_180")
    h_180 = grouped_p_adjust(
        hand_df.loc[is_180], ["band", "window_start_s", "window_end_s"], q_col="q_fdr"
    )
    h_180 = attach_cluster_p(
        h_180,
        clusters_df.loc[clusters_df["representation"].eq("pair_180")],
        "target",
        ["band", "window_start_s", "window_end_s"],
    )
    h_roi = grouped_p_adjust(
        hand_df.loc[~is_180], ["window_start_s", "window_end_s"], q_col="q_fdr"
    ).assign(cluster_p=np.nan, cluster_q_fdr=np.nan)
    choice_df = _choice_summary_rows(choice_by_win, windows)
    carryover_out = pd.concat(
        [part for part in (h_180, h_roi, choice_df) if not part.empty], ignore_index=True
    )
    return {
        "post_error_pretrial_regions": regions_out,
        "post_error_pretrial_clusters": clusters_df,
        "post_error_pretrial_pcs": pcs_out,
        "prev_hand_carryover_and_choice": carryover_out,
        "post_error_pretrial_sentinels": _sentinel_summary_table(
            sentinel_results, windows, count_cols
        ),
    }


def _collect_band_window_rows(
    band: str,
    win: tuple[float, float],
    sub_list: Sequence[Mapping[str, Any]],
    rois_bi: Mapping[str, np.ndarray],
    rois_pr: Mapping[str, np.ndarray],
    count_cols: Mapping[str, float],
    inputs: PretrialInputs,
    seed_seq: np.random.SeedSequence,
) -> tuple[list[pd.DataFrame], list[pd.DataFrame], list[pd.DataFrame], list[dict[str, Any]]]:
    """Collect region, PC, carryover, and spatial cluster rows for one band and pre-go window."""
    comps = list(inputs.replicated.get(band, ()))
    signs = np.array([inputs.display_signs.get((band, c), 1.0) for c in comps], dtype=float)
    w_head = {"band": band, "window_start_s": win[0], "window_end_s": win[1]}
    reg_f: list[pd.DataFrame] = []
    pc_f: list[pd.DataFrame] = []
    hand_f: list[pd.DataFrame] = []
    cl_r: list[dict[str, Any]] = []
    for contrast in ("post_error", "error_neighbors"):
        arr_360 = np.stack([r["windows"][win][f"{contrast}_360"] for r in sub_list])
        head_360 = {**w_head, "representation": "region_360", "contrast": contrast}
        cl_r += cluster_rows(
            arr_360,
            None,
            head_360,
            seed_seq,
            inputs.n_jobs,
            n_permutations=inputs.n_permutations,
            adjacency=inputs.adj_360,
            space_labels=inputs.sources,
        )
        reg_f.append(one_sample_table(arr_360, inputs.sources, head_360, "mean_beta", "target"))
        if rois_bi:
            head_roi = {**w_head, "representation": "roi_360", "contrast": contrast}
            reg_f.append(
                one_sample_table(
                    roi_means(arr_360, rois_bi), list(rois_bi), head_roi, "mean_beta", "target"
                )
            )
        if comps and f"{contrast}_pc" in sub_list[0]["windows"][win]:
            arr_pc = (
                np.stack([r["windows"][win][f"{contrast}_pc"] for r in sub_list])[
                    :, [c - 1 for c in comps]
                ]
                * signs
            )
            pc_f.append(
                one_sample_table(
                    arr_pc, comps, {**w_head, "contrast": contrast}, "mean_beta", "component"
                ).assign(**count_cols)
            )
    arr_180 = np.stack([r["windows"][win]["prev_hand_180"] for r in sub_list])
    head_180 = {**w_head, "representation": "pair_180", "contrast": "prev_hand"}
    cl_r += cluster_rows(
        arr_180,
        None,
        head_180,
        seed_seq,
        inputs.n_jobs,
        n_permutations=inputs.n_permutations,
        adjacency=inputs.adj_180,
        space_labels=inputs.stems,
    )
    hand_f.append(one_sample_table(arr_180, inputs.stems, head_180, "mean_beta", "target"))
    if rois_pr:
        head_proi = {**w_head, "representation": "roi_pair", "contrast": "prev_hand"}
        hand_f.append(
            one_sample_table(
                roi_means(arr_180, rois_pr), list(rois_pr), head_proi, "mean_beta", "target"
            )
        )
    return reg_f, pc_f, hand_f, cl_r


def pretrial_history_tables(
    by_band: Mapping[str, Sequence[Mapping[str, Any]]],
    sentinel_results: Sequence[Mapping[str, Any]],
    inputs: PretrialInputs,
) -> dict[str, pd.DataFrame]:
    """Assemble group pretrial region, cluster, PC, carryover/choice, and sentinel tables."""
    seed_seq = np.random.SeedSequence(inputs.seed)
    rois_bi = {k: v for k, v in rois_360(inputs.sources).items() if v.size}
    rois_pr = {
        k: v for k, v in roi_columns(inputs.stems, const.REGIONAL_ROI_STEMS).items() if v.size
    }
    count_cols = _count_summary([r["counts"] for r in sentinel_results])
    cluster_rows_all: list[dict[str, Any]] = []
    reg_frames: list[pd.DataFrame] = []
    pc_frames: list[pd.DataFrame] = []
    hand_frames: list[pd.DataFrame] = []
    choice_by_win: dict[tuple[float, float], list[Mapping[str, Any]]] = {
        win: [] for win in inputs.windows
    }
    for band, sub_list in by_band.items():
        for win in inputs.windows:
            rf, pf, hf, cr = _collect_band_window_rows(
                band, win, sub_list, rois_bi, rois_pr, count_cols, inputs, seed_seq
            )
            reg_frames += rf
            pc_frames += pf
            hand_frames += hf
            cluster_rows_all += cr
            choice_by_win[win].extend(r["choice"][win] for r in sub_list if win in r["choice"])
    return _adjust_pretrial_outputs(
        reg_frames,
        pc_frames,
        hand_frames,
        cluster_rows_all,
        choice_by_win,
        sentinel_results,
        count_cols,
        inputs.windows,
    )


__all__ = [
    "PretrialInputs",
    "prepare_pretrial_history",
    "pretrial_history_tables",
    "subject_pretrial_band",
    "subject_pretrial_sentinels",
]
