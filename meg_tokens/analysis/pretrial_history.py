"""Previous-hand carryover of power before the go cue, and its relation to the next choice."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from typing import Any

from coco_pipe.dim_reduction import window_mask
import numpy as np
import pandas as pd

from meg_tokens.analysis.lateralization import (
    attach_cluster_p,
    cluster_rows,
    one_sample_table,
    pair_difference,
    roi_columns,
    roi_means,
)
from meg_tokens.behavior.analyses.sequential import ordered_task_runs
from meg_tokens.behavior.math.inference import (
    adjust_p,
    finite_mean,
    ols_beta,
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

    stems: Sequence[str]
    adj_180: Any
    windows: Sequence[tuple[float, float]]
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
    if n_ok < 2 or y.sum() in (0.0, float(n_ok)):
        return {"beta": np.nan, "n_trials": n_ok, "converged": False}
    z_pow = _standardize(power[ok])
    if np.ptp(z_pow) == 0.0:
        return {"beta": np.nan, "n_trials": n_ok, "converged": False}
    core = np.column_stack([np.ones(n_ok, dtype=float), z_pow])
    z_eye = np.column_stack([_standardize(eye[ok, j]) for j in range(eye.shape[1])])
    design = _full_rank_nuisance(core, np.column_stack([base_covs[ok], z_eye]))
    if n_ok <= design.shape[1]:
        return {"beta": np.nan, "n_trials": n_ok, "converged": False}
    res = firth_logistic(design, y)
    converged = bool(res["converged"])
    beta = float(res["params"][1]) if converged else np.nan
    return {"beta": beta, "n_trials": n_ok, "converged": converged}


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
    """Link each trial to the one before it, on all behavioural trials before MEG exclusions."""
    sub_feat = features.loc[features["subject"].astype(str).eq(str(subject))]
    ordered = ordered_task_runs(sub_feat).reset_index(drop=True)
    grouped = ordered.groupby(["subject", "condition", "run"], sort=False)
    pos = ordered["run_trial_index"].astype(float)
    prev_ok = (pos - grouped["run_trial_index"].shift(1).astype(float)).abs().eq(1)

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
    reg_base = np.column_stack(
        [reg_prev_err, reg_prev_right, reg_z_dt, reg_pclass, reg_time, reg_runs]
    )
    return {
        "reg_rows": meg_idx.loc[reg_mask].to_numpy(dtype=int),
        "reg_base": reg_base,
        **_firth_history_design(ordered, elig_cur, prev_ok, class_code, init_ms, meg_idx),
        "n_linked": int(reg_mask.sum()),
    }


def subject_pretrial_sentinels(
    sentinels: Mapping[str, np.ndarray],
    history: Mapping[str, Any],
    times: np.ndarray,
    windows: Sequence[tuple[float, float]],
) -> tuple[dict[tuple[float, float], dict[str, np.ndarray]], dict[str, Any]]:
    """Eye covariates before the go cue, and the previous-hand effect on each sentinel."""
    eye_by_win: dict[tuple[float, float], dict[str, np.ndarray]] = {}
    effects: dict[tuple[float, float], np.ndarray] = {}
    reg_rows = history["reg_rows"]
    for win in windows:
        w_mask = window_mask(times, win, tol=const.WINDOW_TOL_S)
        eye_rms = root_mean_square([sentinels["veog"], sentinels["heog"]], w_mask)
        heog_signed = finite_mean(sentinels["heog"][:, w_mask], axis=1)
        rim = np.column_stack(
            [finite_mean(sentinels[n][:, w_mask], axis=1) for n in const.SENTINEL_RIM_BANDS_HZ]
        )
        y_sent = np.column_stack([eye_rms, rim, heog_signed])
        eye_by_win[win] = {"rms": eye_rms, "heog_signed": heog_signed}
        effects[win] = ols_beta(y_sent[reg_rows], history["reg_base"], column=1)
    return eye_by_win, {"effects": effects, "n_linked": history["n_linked"]}


def subject_pretrial_band(
    raw_db_power: np.ndarray,
    history: Mapping[str, Any],
    eye_by_window: Mapping[tuple[float, float], Mapping[str, np.ndarray]],
    times: np.ndarray,
    windows: Sequence[tuple[float, float]],
    rois_180: Mapping[str, np.ndarray],
    *,
    fit_choice: bool = False,
) -> dict[str, Any]:
    """One participant and band's eye-adjusted previous-hand carryover and choice fits."""
    reg_rows = history["reg_rows"]
    out: dict[str, Any] = {"windows": {}, "choice": {}}
    for win in windows:
        w_mask = window_mask(times, win, tol=const.WINDOW_TOL_S)
        y_360 = finite_mean(raw_db_power[:, :, w_mask], axis=2)
        y_180 = pair_difference(y_360, axis=-1)
        eye_rms = eye_by_window[win]["rms"]
        heog_signed = eye_by_window[win]["heog_signed"]
        x = np.column_stack([history["reg_base"], eye_rms[reg_rows], heog_signed[reg_rows]])
        out["windows"][win] = ols_beta(y_180[reg_rows], x, column=1).astype(np.float32)
        if fit_choice:
            m1_lr = roi_means(y_180, {"M1_S1": rois_180["M1_S1"]})[:, 0]
            out["choice"][win] = {
                subset: _fit_firth_choice(m1_lr, history, eye_rms, heog_signed, subset)
                for subset in const.PRETRIAL_CHOICE_SUBSETS
            }
    return out


def _choice_summary_rows(
    choice_by_win: Mapping[tuple[float, float], Sequence[Mapping[str, Any]]],
    windows: Sequence[tuple[float, float]],
) -> pd.DataFrame:
    """Group Student-t and BH summary of M1/S1 beta Firth choice-carryover log-odds slopes."""
    subsets = const.PRETRIAL_CHOICE_SUBSETS
    frames: list[pd.DataFrame] = []
    for win in windows:
        entries = choice_by_win.get(win, ())
        if not entries:
            continue
        betas = np.array([[e[s]["beta"] for s in subsets] for e in entries], dtype=float)
        head = {
            "band": "beta",
            "representation": "choice_firth",
            "target": "M1_S1",
            "contrast": "right_choice",
            "window_start_s": win[0],
            "window_end_s": win[1],
        }
        df = one_sample_table(betas, subsets, head, "mean_beta", "subset")
        df["n_nonconverged"] = [int(sum(not e[s]["converged"] for e in entries)) for s in subsets]
        df["mean_n_trials"] = [float(np.mean([e[s]["n_trials"] for e in entries])) for s in subsets]
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return adjust_p(pd.concat(frames, ignore_index=True), ["window_start_s", "window_end_s"])


def _sentinel_summary_table(
    sentinel_results: Sequence[Mapping[str, Any]], windows: Sequence[tuple[float, float]]
) -> pd.DataFrame:
    """Group previous-hand effect on each sentinel, by window before the go cue."""
    n_linked = float(np.mean([r["n_linked"] for r in sentinel_results]))
    frames = [
        one_sample_table(
            np.stack([r["effects"][win] for r in sentinel_results]),
            const.PRETRIAL_SENTINEL_NAMES,
            {"window_start_s": win[0], "window_end_s": win[1], "mean_n_linked": n_linked},
            "mean_beta",
            "sentinel",
        )
        for win in windows
    ]
    return adjust_p(pd.concat(frames, ignore_index=True), ["window_start_s", "window_end_s"])


def pretrial_history_tables(
    by_band: Mapping[str, Sequence[Mapping[str, Any]]],
    sentinel_results: Sequence[Mapping[str, Any]],
    inputs: PretrialInputs,
) -> dict[str, pd.DataFrame]:
    """Group tables of the previous-hand carryover, the choice model and the sentinels.

    Parcel-pair p values are adjusted within band and window, and carry the p of the spatial
    cluster holding the pair; region p values are adjusted over bands and regions.
    """
    seed_seq = np.random.SeedSequence(inputs.seed)
    window_cols = ["window_start_s", "window_end_s"]
    rois = {k: v for k, v in roi_columns(inputs.stems, const.REGIONAL_ROI_STEMS).items() if v.size}
    clusters: list[dict[str, Any]] = []
    pairs: list[pd.DataFrame] = []
    regions: list[pd.DataFrame] = []
    choices: dict[tuple[float, float], list[Mapping[str, Any]]] = {}
    for (band, subjects), win in product(by_band.items(), inputs.windows):
        values = np.stack([r["windows"][win] for r in subjects])
        head = {"band": band, "window_start_s": win[0], "window_end_s": win[1]}
        head |= {"representation": "pair_180", "contrast": "prev_hand"}
        clusters += cluster_rows(
            values,
            None,
            head,
            seed_seq,
            inputs.n_jobs,
            n_permutations=inputs.n_permutations,
            adjacency=inputs.adj_180,
            space_labels=inputs.stems,
        )
        pairs.append(one_sample_table(values, inputs.stems, head, "mean_beta", "target"))
        head |= {"representation": "roi_pair"}
        regions.append(
            one_sample_table(roi_means(values, rois), list(rois), head, "mean_beta", "target")
        )
        choices.setdefault(win, []).extend(r["choice"][win] for r in subjects if r["choice"])
    clusters_df = adjust_p(
        pd.DataFrame(clusters).rename(columns={"mean_diff": "mean_beta"}),
        window_cols,
        ["band"],
        p_col="p_cluster",
    )
    family = ["band", *window_cols]
    pairs_df = attach_cluster_p(
        adjust_p(pd.concat(pairs, ignore_index=True), family), clusters_df, "target", family
    )
    regions_df = adjust_p(pd.concat(regions, ignore_index=True), window_cols)
    return {
        "carryover_and_choice": pd.concat(
            [pairs_df, regions_df, _choice_summary_rows(choices, inputs.windows)],
            ignore_index=True,
        ),
        "clusters": clusters_df,
        "sentinels": _sentinel_summary_table(sentinel_results, inputs.windows),
    }


__all__ = [
    "PretrialInputs",
    "prepare_pretrial_history",
    "pretrial_history_tables",
    "subject_pretrial_band",
    "subject_pretrial_sentinels",
]
