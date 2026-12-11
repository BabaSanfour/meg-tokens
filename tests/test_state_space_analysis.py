"""Exact-number synthetic tests of the state-space statistics, settings and layout."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from meg_tokens.analysis import state_space_stats as ss
from meg_tokens.cli.main import build_parser
from meg_tokens.core import StateSpaceAnalysisConfig, StateSpaceConfig, constants as C
from meg_tokens.io import (
    StateSpaceAnalysisLayout,
    shift_tag,
)


def _c12(times: np.ndarray, scores: np.ndarray, count: int = 5) -> dict[str, object]:
    cnt = np.full(scores.shape[:2], count)
    return {"times": times, "scores": scores, "counts": cnt, "names": C.TWELVE_CONDITIONS}


def _make_urgency_class12(
    *,
    n_sub: int = 16,
    sign: float = 1.0,
    slope: float = 2.0,
    rl_diff: float = 0.0,
    em_diff: float = 0.0,
    flip_idx: int | None = None,
) -> dict[str, object]:
    times, names = np.linspace(-1.0, 0.0, 21), C.TWELVE_CONDITIONS
    rl = np.array([1.0 if c.endswith("-right") else -1.0 for c in names])
    em = np.array([("-easy-" in c) - ("-misleading-" in c) for c in names], dtype=float)
    d = np.where(np.arange(len(names)) == (-1 if flip_idx is None else flip_idx), -sign, sign)
    s_idx = np.arange(n_sub)
    rl_jit = 0.002 * np.where(s_idx % 2 == 0, 1.0, -1.0)[:, None] * rl
    em_jit = 0.002 * np.where((s_idx // 2) % 2 == 0, 1.0, -1.0)[:, None] * em
    b_c = slope + 0.5 * rl_diff * rl + 0.5 * em_diff * em
    eff = d * (b_c + np.linspace(-0.04, 0.04, n_sub)[:, None] + rl_jit + em_jit)
    sc = np.zeros((n_sub, len(names), times.size, 2))
    sc[..., 0] = eff[:, :, None] * times
    return _c12(times, sc, count=10)


def _same_rise_records(
    rl: list[float], em: list[float], *, sparse: int | None = None
) -> list[dict[str, object]]:
    """Enter-lock records whose trials have slope 2 + rl/2 (right) or - rl/2 (left), plus em/2
    (Easy) or - em/2 (Misleading). Every group holds the same decision times, so the matched
    draws take every trial and the matched contrasts equal rl and em exactly. Participant
    ``sparse`` keeps 2 correct Easy trials per side and speed: 8 matched Easy - Misleading
    trials per group, below the minimum of 10.
    """
    times = np.linspace(-1.0, 0.0, 21)
    rows = [
        (sp, cls, side, dt)
        for sp in C.TASK_CONDITIONS
        for cls in C.TRIAL_CLASSES
        for side in (1, 2)
        for dt in np.arange(600.0, 1200.0, 100.0)
    ]
    cols = "condition trial_class_name choice_side dt_ms".split()
    base = pd.DataFrame(rows, columns=cols).assign(primary_analysis_eligible=True, isCorrect=True)
    cls_term = base["trial_class_name"].map({"easy": 0.5, "ambiguous": 0.0, "misleading": -0.5})
    side_term = np.where(base["choice_side"].eq(1), 0.5, -0.5)
    out = []
    for i, (a, b) in enumerate(zip(rl, em, strict=True)):
        tr = base.copy()
        if i == sparse:
            tr.loc[tr["trial_class_name"].eq("easy") & tr["dt_ms"].gt(700.0), "isCorrect"] = False
        slope = 2.0 + a * side_term + b * cls_term.to_numpy()
        scores = (slope[:, None] * times)[None, :, :, None]
        rec = dict(subject=f"H{i + 1:02d}", trials=tr, times=times, scores=scores)
        out.append({**rec, "bands": ["beta"]})
    return out


def _urg_df(specs: list[tuple[str, int, float, bool]]) -> pd.DataFrame:
    cols = (
        "cell band component test_type contrast_or_class mean_val t passed n_subjects "
        "n_subjects_left_out ci90_low ci90_high ci90_max_abs rise_abs_mean_slope "
        "ci90_max_abs_over_rise"
    )
    same = (16, 0, -0.1, 0.1, 0.1, 1.0, 0.1)
    rows = [
        ("dss_sloreta", b, c, *row)
        for b, c, t_val, ok in specs
        for row in (
            ("rise_summary", "min_abs_t", 1.0, t_val, ok, 16, *[np.nan] * 6),
            ("same_rise", "right_minus_left", 0.0, np.nan, True, *same),
            ("same_rise", "easy_minus_misleading", 0.0, np.nan, True, *same),
        )
    ]
    return pd.DataFrame(rows, columns=cols.split())


def _fast_slow_records(offsets: list[tuple[float, float]]) -> list[dict[str, object]]:
    """Fast and Slow share 20 decision times (plus 5 Slow trials outside the shared range).

    Component k scores 2 * dt (s) + offsets[i][k] in Fast and 2 * dt in Slow trials.
    """
    dt_f = np.linspace(600.0, 1400.0, 20)
    dts, conds = np.concatenate([dt_f, dt_f, np.full(5, 3000.0)]), ["Fast"] * 20 + ["Slow"] * 25
    tr = pd.DataFrame(dict(primary_analysis_eligible=True, condition=conds, dt_ms=dts))
    is_fast = np.array(conds) == "Fast"
    out = []
    for i, offs in enumerate(offsets):
        y = 2.0 * (dts / 1000.0)[:, None] + np.where(is_fast[:, None], offs, 0.0)
        sc = np.broadcast_to(y[None, :, None, :], (1, dts.size, 3, 2)).copy()
        rec = dict(subject=f"H{i + 1:02d}", trials=tr, times=np.linspace(-0.2, 0.0, 3))
        out.append({**rec, "scores": sc, "bands": ["beta"]})
    return out


def _fast_slow_check_records(deltas: list[float], err: float) -> list[dict[str, object]]:
    """Fast and Slow share 20 decision times (600 to 1360 ms), four per matched bin.

    Per bin, Fast holds Easy, Easy, Ambiguous, Misleading and Slow holds Easy, Ambiguous,
    Misleading, Misleading; the last trial of each four is an error in both speeds. Score:
    deltas[i] in Fast, plus 1 (Easy), 0 (Ambiguous) or -1 (Misleading), plus ``err`` on Slow
    errors.
    """
    k = np.arange(20)
    dts = np.tile(600.0 + 40.0 * k, 2)
    conds = np.repeat(["Fast", "Slow"], 20)
    fast_cls = np.array(["easy", "easy", "ambiguous", "misleading"])[k % 4]
    slow_cls = np.array(["easy", "ambiguous", "misleading", "misleading"])[k % 4]
    classes = np.concatenate([fast_cls, slow_cls])
    correct = np.tile(k % 4 != 3, 2)
    tr = pd.DataFrame(
        dict(
            primary_analysis_eligible=True,
            isCorrect=correct,
            condition=conds,
            trial_class_name=classes,
            dt_ms=dts,
        )
    )
    cls_off = pd.Series(classes).map({"easy": 1.0, "ambiguous": 0.0, "misleading": -1.0})
    err_off = np.where((conds == "Slow") & ~correct, err, 0.0)
    out = []
    for i, delta in enumerate(deltas):
        y = np.where(conds == "Fast", delta, 0.0) + cls_off.to_numpy() + err_off
        sc = np.broadcast_to(y[None, :, None, None], (1, dts.size, 3, 1)).copy()
        rec = dict(subject=f"H{i + 1:02d}", trials=tr, times=np.linspace(-0.2, 0.0, 3))
        out.append({**rec, "scores": sc, "bands": ["beta"]})
    return out


def _commit_records(n_sub: int = 8) -> list[dict[str, object]]:
    t_dec, t_go = np.array([-0.2, -0.1, 0.0, 0.1]), np.array([-0.5, -0.35, -0.2])
    conds, classes = np.repeat(["Fast", "Slow"], 15), np.tile(C.TRIAL_CLASSES, 10)
    is_fast = (conds == "Fast").astype(float)
    cls_off = np.where(classes == "ambiguous", 0.7, np.where(classes == "misleading", -0.4, 0.0))
    ids, sides, rng = [f"t{i}" for i in range(30)], np.tile([1, 2], 15), np.random.default_rng(7)
    y_base, out = 10.0 * is_fast + cls_off, []
    for s_i in range(n_sub):
        dt = np.where(conds == "Fast", rng.uniform(700, 1200, 30), rng.uniform(1300, 2200, 30))
        log_dt = np.log(dt / 1000.0)
        y_pre = 1.0 + 0.5 * is_fast + 1.0 * log_dt
        y_c = 2.0 * log_dt + y_base + y_pre
        dec_sc, go_sc = np.zeros((1, 30, 4, 2)), np.zeros((1, 30, 3, 2))
        dec_sc[0, :, :, 0], dec_sc[0, :, :, 1] = y_c[:, None], y_base[:, None]
        dec_sc[0, :, 3, 0], go_sc[0, :, :, 0] = y_c + 3.0 * log_dt, y_pre[:, None]
        tr = pd.DataFrame(
            dict(
                trial_id=ids,
                primary_analysis_eligible=True,
                condition=conds,
                trial_class_name=classes,
                choice_side=sides,
                dt_ms=dt,
            )
        )
        out.append(
            dict(
                subject=f"H{s_i + 1:02d}",
                bands=["beta"],
                decision_trials=tr,
                decision_times=t_dec,
                decision_scores=dec_sc,
                go_trials=tr,
                go_times=t_go,
                go_scores=go_sc[:, ::-1],
                go_trial_ids=ids[::-1],
                enter_trials=tr,
                enter_times=t_dec,
                enter_scores=dec_sc,
            )
        )
    return out


def _varied_commit_records(n_sub: int = 6) -> list[dict]:
    """``_commit_records`` whose slopes before estimated commitment vary across participants.

    Participant s = 0, 1, ... has slope 3 + 0.1 s² (PC1) and 0.5 + 0.2 s (PC2) before
    estimated commitment; before the press the slopes stay 3 (PC1) and 0 (PC2).
    """
    out = _commit_records(n_sub)
    for s_i, rec in enumerate(out):
        log_dt = np.log(rec["decision_trials"]["dt_ms"].to_numpy() / 1000.0)[:, None]
        dec = rec["decision_scores"].copy()
        dec[0, :, :, 0] += 0.1 * s_i**2 * log_dt
        dec[0, :, :, 1] += (0.5 + 0.2 * s_i) * log_dt
        rec["decision_scores"] = dec
    return out


def _rise_records(n_sub: int = 2) -> list[dict]:
    """Fast and Slow trials at decision times 0.60 to 1.36 s (40 ms steps) in both blocks.

    The score is 5 (6 in Fast) before estimated commitment and 2 × decision time (s) before
    the go cue, so the rise is 5 (6 in Fast) − 2 × decision time (s).
    """
    dt = np.tile(600.0 + 40.0 * np.arange(20), 2)
    conds = np.repeat(["Fast", "Slow"], 20)
    ids = [f"t{i}" for i in range(40)]
    tr = pd.DataFrame(
        dict(
            trial_id=ids,
            primary_analysis_eligible=True,
            condition=conds,
            trial_class_name=np.resize(C.TRIAL_CLASSES, 40),
            choice_side=np.tile([1, 2], 20),
            dt_ms=dt,
        )
    )
    commit = 5.0 + (conds == "Fast")
    dec_sc = np.broadcast_to(commit[None, :, None, None], (1, 40, 3, 1)).copy()
    go_sc = np.broadcast_to((2.0 * dt / 1000.0)[None, :, None, None], (1, 40, 3, 1)).copy()
    t_dec = np.array([-0.4, -0.2, 0.0])
    rec = dict(
        bands=["beta"],
        decision_trials=tr,
        decision_times=t_dec,
        decision_scores=dec_sc,
        go_trials=tr,
        go_times=np.array([-0.5, -0.35, -0.2]),
        go_scores=go_sc[:, ::-1],
        go_trial_ids=ids[::-1],
        enter_trials=tr,
        enter_times=t_dec,
        enter_scores=dec_sc,
    )
    return [{**rec, "subject": f"H{s + 1:02d}"} for s in range(n_sub)]


def test_glasser_22_sections_cover_all_180_stems_uniquely() -> None:
    stems = [s for grp in C.GLASSER_SECTIONS.values() for s in grp]
    assert (len(C.GLASSER_SECTIONS), len(stems), len(set(stems))) == (22, 180, 180)


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_urgency_rise_passes_both_signs_and_rejects_flip(sign: float) -> None:
    records = _same_rise_records([0.0] * 4, [0.0] * 4)

    def _run(**kw) -> pd.DataFrame:
        dat = {"beta": _make_urgency_class12(sign=sign, **kw)}
        return ss.evaluate_urgency_gate("dss_sloreta", dat, records, {"beta": [1]})

    urg, key = _run(), "contrast_or_class"
    by_c = urg.set_index(key)
    assert bool(by_c.loc["min_abs_t", "passed"])
    assert float(by_c.loc["min_abs_t", "mean_val"]) == pytest.approx(sign * 2.0, abs=1e-10)
    assert ss.compute_display_signs(urg, pd.DataFrame())[("beta", 1)] == sign
    assert not bool(_run(flip_idx=3).set_index(key).loc["min_abs_t", "passed"])


@pytest.mark.parametrize(
    ("rl_shift", "em_shift", "passed"),
    [(0.0, 0.0, (True, True)), (1.5, 0.0, (False, True)), (0.0, 1.5, (True, False))],
)
def test_urgency_same_rise_limit_relative_to_rise(
    rl_shift: float, em_shift: float, passed: tuple[bool, bool]
) -> None:
    rl = rl_shift + np.linspace(-0.2, 0.3, 8)
    em = em_shift + np.linspace(-0.3, 0.2, 8)
    records = _same_rise_records(list(rl), list(em), sparse=0)
    table = ss.evaluate_urgency_gate(
        "dss_sloreta", {"beta": _make_urgency_class12()}, records, {"beta": [1]}
    )
    same = table.query("test_type == 'same_rise'").set_index("contrast_or_class")
    for label, vals, n_out, ok in (
        ("right_minus_left", rl, 0, passed[0]),
        ("easy_minus_misleading", em[1:], 1, passed[1]),
    ):
        half = float(stats.t.ppf(0.95, vals.size - 1) * vals.std(ddof=1) / np.sqrt(vals.size))
        lo, hi = vals.mean() - half, vals.mean() + half
        d_max = max(abs(lo), abs(hi))
        row = same.loc[label]
        assert (row["n_subjects"], row["n_subjects_left_out"], row["passed"]) == (
            vals.size,
            n_out,
            ok,
        )
        cols = ["mean_val", "ci90_low", "ci90_high", "ci90_max_abs", "rise_abs_mean_slope"]
        exp = [vals.mean(), lo, hi, d_max, 2.0]
        assert row[cols].to_numpy(float) == pytest.approx(exp, abs=1e-9)
        assert row["ci90_max_abs_over_rise"] == pytest.approx(d_max / 2.0, abs=1e-9)
    rise = table.query("test_type == 'rise_summary'")
    assert rise["passed"].all() and "equivalence_bound_dz" not in table


def test_naming_ranks_urgency_passers_and_marks_unmet() -> None:
    rep_df = pd.DataFrame(
        [
            ("beta", 1, 0.5, True),
            ("beta", 2, 0.2, True),
            ("theta", 1, 0.4, True),
            ("theta", 2, 0.1, False),
        ],
        columns="band component evr named".split(),
    )
    src = ["L_4_ROI-lh", "R_4_ROI-rh", "L_V1_ROI-lh", "R_V1_ROI-rh"]
    comps = {
        "beta": np.array([[0.9, 0.4, 0.0, 0.0], [0.8, 0.6, 0.0, 0.0]]),
        "theta": np.array([[0.0, 0.0, 0.9, 0.4], [0.0, 0.0, 0.5, 0.5]]),
    }
    anat_df, _ = ss.compute_anatomical_loadings(
        "dss_sloreta", comps, {"beta": src, "theta": src}, {"beta": [1, 2], "theta": [1]}
    )
    urg_df = _urg_df([("beta", 1, 8.5, True), ("beta", 2, 12.0, True), ("theta", 1, 1.0, False)])
    naming = ss.build_naming_criteria("dss_sloreta", rep_df, anat_df, urg_df, pd.DataFrame())
    urg = naming.loc[naming["candidate_label"] == "urgency"].set_index(["band", "component"])
    cols = ["rank_among_passers", "gate_status", "assigned_quoted_label"]
    assert tuple(urg.loc[("beta", 2), cols]) == (1, "primary", "urgency")
    assert tuple(urg.loc[("beta", 1), cols]) == (2, "secondary_passer", "")
    assert tuple(urg.loc[("theta", 1), cols[1:]]) == ("gate_unmet", "")
    same_cols = ["urgency_rl_ci90_max_abs_over_rise", "urgency_em_n", "urgency_rise_abs_mean_slope"]
    assert tuple(urg.loc[("beta", 2), same_cols]) == (0.1, 16, 1.0)
    prov = naming.query("replicated == True and candidate_label in ('choice', 'evidence')")
    assert len(prov) == 6 and (prov["gate_status"] == "provisional").all()


def test_cluster_windows_exact() -> None:
    times = np.arange(-3, 5) / 10.0
    win, sv = (times >= 0.0) & (times <= 0.2), 3.0 + np.linspace(-0.3, 0.3, 12)
    pulse, sc = np.where(win, sv[:, None], 0.0), np.zeros((12, 4, times.size, 2))
    sc[:, :2, :, 0] = pulse[:, None, :]
    sc[:, ::2, :, 1] = pulse[:, None, :]
    sc[:, :2, :, 1] += 0.5 * pulse[:, None, :]
    proj = {"times": times, "fit_scores": sc, "fit_names": list(C.FIT_GROUP_QUERIES)}
    cl_df = ss.compute_lock_timecourse_clusters(
        "decision",
        {"beta": proj},
        {"beta": [1, 2]},
        {("beta", 1): "urgency"},
        seed=42,
        n_permutations=200,
    )
    fms = cl_df.query("contrast == 'fast_minus_slow'")
    rl = cl_df.query("contrast == 'right_minus_left'")
    r1 = fms.loc[fms["component"] == 1].iloc[0]
    r2 = rl.loc[rl["component"] == 2].iloc[0]
    assert len(fms) == 2 and rl.loc[rl["component"] == 1, "q_fdr"].iloc[0] == 1.0
    assert (r1["t_start_s"], r1["t_end_s"], r2["t_start_s"], r2["t_end_s"]) == pytest.approx(
        (0.0, 0.2, 0.0, 0.2), abs=1e-12
    )
    assert (r1["mean_diff"], r1["cohens_dz"]) == pytest.approx(
        (3.0, 3.0 / float(np.std(sv, ddof=1))), abs=1e-12
    )
    assert float(r2["q_fdr"]) == pytest.approx(2.0 * float(r2["p_cluster"]), abs=1e-12)
    assert float(r1["q_fdr"]) < 0.05 and float(r2["q_fdr"]) < 0.05


def test_cluster_bh_uses_one_p_per_tested_component() -> None:
    table = pd.DataFrame(
        {
            "lock": "decision",
            "contrast": "fast_minus_slow",
            "band": "beta",
            "component": [1, 2, 3, 3, 4],
            "n_subjects": [8, 8, 8, 8, 1],
            "cluster_idx": [0, 1, 1, 2, 0],
            "p_cluster": [np.nan, 0.03, 0.01, 0.2, np.nan],
            "cluster_forming_t": [2.36, 2.36, 2.36, 2.36, np.nan],
        }
    )
    result = ss._cluster_component_fdr(table, ("lock", "contrast"))
    assert result["q_fdr"].to_numpy() == pytest.approx(
        [1.0, 0.045, 0.03, 0.03, np.nan], nan_ok=True
    )
    pd.testing.assert_frame_equal(result[table.columns], table)


def test_fast_slow_gatekeeping_on_named_components_with_holm() -> None:
    offsets = [(3.0, 0.5), (3.2, -0.4), (2.8, 0.3), (3.1, -0.2), (2.9, 0.1), (3.3, 0.6)]
    records = _fast_slow_records(offsets)
    tied = {**records[0], "trials": records[0]["trials"].assign(dt_ms=1000.0)}
    labels = {("beta", 1): "urgency"}

    def _run(named: dict[str, list[int]]) -> pd.DataFrame:
        return ss.compute_shared_quintile_fast_vs_slow("decision", [*records, tied], named, labels)

    schema = (
        "band component assigned_label lock window n_subjects mean_diff ci95_low ci95_high t p "
        "n_positive mean_n_common_bins n_subjects_excluded p_holm"
    ).split()
    none = _run({"beta": []})
    assert none.empty and list(none.columns) == schema
    one = _run({"beta": [1]}).set_index("window")
    d1, d2 = (np.array([o[k] for o in offsets]) for k in (0, 1))
    p1, p2 = (float(stats.ttest_1samp(d, 0.0).pvalue) for d in (d1, d2))
    row = one.loc["pre_500ms"]
    assert tuple(row[["band", "component", "assigned_label", "lock"]]) == (
        "beta",
        1,
        "urgency",
        "decision",
    )
    assert (row["mean_diff"], row["p"], row["p_holm"]) == pytest.approx((d1.mean(), p1, p1))
    exp = (6, 1, 6, 30 / 7)
    got = ("n_subjects", "n_subjects_excluded", "n_positive", "mean_n_common_bins")
    assert tuple(row[list(got)]) == pytest.approx(exp)
    two = _run({"beta": [1, 2]}).query("window == 'pre_500ms'").set_index("component")
    lo_p, hi_p = sorted((p1, p2))
    holm = {lo_p: min(1.0, 2.0 * lo_p)}
    holm[hi_p] = max(holm[lo_p], hi_p)
    assert two["p_holm"].tolist() == pytest.approx([holm[p1], holm[p2]])
    assert two["mean_diff"].tolist() == pytest.approx([d1.mean(), d2.mean()])


def test_fast_slow_checks_and_per_bin_table_exact() -> None:
    deltas, err = [1.0 + 0.1 * i for i in range(6)], 1.1
    records = _fast_slow_check_records(deltas, err)
    order = {f"H{i + 1:02d}": ("fast" if i % 2 == 0 else "slow") for i in range(6)}
    named, labels = {"beta": [1]}, {("beta", 1): "urgency"}
    all_trials = np.array(deltas) + 0.25 - (err - 1.0) / 4.0
    test = ss.compute_shared_quintile_fast_vs_slow("decision", records, named, labels)
    assert test.set_index("window").loc["pre_500ms", "mean_diff"] == pytest.approx(
        all_trials.mean()
    )
    checks = ss.compute_fast_slow_checks("decision", records, named, labels, order)
    chk = checks.query("window == 'pre_500ms'").set_index("check")
    v_f, v_s = all_trials[::2], all_trials[1::2]
    exp_mean = {
        "correct_trials_only": np.mean(deltas) + 2.0 / 3.0,
        "trial_class_matched": np.mean(deltas) - 2.0 * err / 11.0,
        "fast_block_first": v_f.mean(),
        "slow_block_first": v_s.mean(),
        "fast_first_minus_slow_first": v_f.mean() - v_s.mean(),
        "adjusted_for_block_order": 0.5 * (v_f.mean() + v_s.mean()),
    }
    assert list(chk.index) == list(exp_mean)
    assert chk["mean_diff"].to_numpy() == pytest.approx(list(exp_mean.values()), abs=1e-10)
    assert chk["n_subjects"].tolist() == [6, 6, 3, 3, 6, 6]
    assert (chk["n_subjects_excluded"] == 0).all()
    pooled_var = 0.5 * (v_f.var(ddof=1) + v_s.var(ddof=1))
    welch_t = (v_f.mean() - v_s.mean()) / np.sqrt(v_f.var(ddof=1) / 3 + v_s.var(ddof=1) / 3)
    adj_t = 0.5 * (v_f.mean() + v_s.mean()) / (0.5 * np.sqrt(pooled_var * (2.0 / 3.0)))
    assert chk.loc["fast_first_minus_slow_first", "t"] == pytest.approx(welch_t, abs=1e-9)
    assert chk.loc["adjusted_for_block_order", "t"] == pytest.approx(adj_t, abs=1e-9)
    bins = ss.compute_fast_slow_bins("decision", records, named, labels)
    first = bins.query("window == 'pre_500ms' and subject == 'H01'").set_index(["bin", "speed"])
    assert len(bins) == 6 * 2 * C.QUINTILE_COUNT
    assert tuple(first.loc[(1, "Fast"), ["mean_score", "n_trials", "mean_dt_s"]]) == pytest.approx(
        (deltas[0] + 0.25, 4, 0.66)
    )
    assert tuple(first.loc[(5, "Slow"), ["mean_score", "n_trials", "mean_dt_s"]]) == pytest.approx(
        ((err - 1.0) / 4.0, 4, 1.3)
    )


def test_commitment_and_rise_slopes_decouple_speed_offset() -> None:
    args = ("dss_sloreta", _commit_records(n_sub=8), {"beta": [1, 2]}, {("beta", 1): "urgency"})
    col = "mean_beta_log_dt"
    reg_df, _, _ = ss.compute_commitment_dt_regression(*args)
    sub = reg_df.loc[reg_df["speed_scope"] == "all"].set_index(["component", "outcome"])
    keys = [(1, "commit_level"), (1, "pretoken_to_commit_rise"), (2, "commit_level")]
    assert [float(sub.loc[k, col]) for k in keys] == pytest.approx([3.0, 2.0, 0.0], abs=1e-10)
    assert sub.loc[(1, "commit_level"), "window_s"] == "-0.50_0.00s"
    assert sub.loc[(1, "press_level"), "window_s"] == "-0.50_0.00s"
    # Commitment 0.1 s later: the window covers -0.4 to 0.1 s, where the last sample adds
    # 3 log(dt); the press window is unchanged.
    reg_s, _, _ = ss.compute_commitment_dt_regression(*args, time_shift_s=0.1)
    sh = reg_s.loc[reg_s["speed_scope"] == "all"].set_index(["component", "outcome"])
    assert sh.loc[(1, "commit_level"), "window_s"] == "-0.40_0.10s"
    assert sh.loc[(1, "press_level"), "window_s"] == "-0.50_0.00s"
    shifts = sh.loc[1, "shift_s"].to_dict()
    assert shifts == {
        "commit_level": 0.1,
        "pretoken_to_commit_rise": 0.1,
        "press_level": 0.0,
        "commit_minus_press": 0.1,
    }
    keys_s = [*keys[:2], (1, "press_level"), (1, "commit_minus_press")]
    assert [float(sh.loc[k, col]) for k in keys_s] == pytest.approx(
        [3.75, 2.75, 3.0, 0.75], abs=1e-10
    )


def test_commitment_dt_regression_named_components_only_with_holm_exact() -> None:
    def _unread():
        raise AssertionError("single trials read without a named component")
        yield {}

    labels = {("beta", 1): "urgency", ("beta", 2): "urgency"}
    reg0, slopes0, rise0 = ss.compute_commitment_dt_regression(
        "dss_sloreta", _unread(), {"beta": []}, labels
    )
    assert reg0.empty and slopes0.empty and rise0.empty
    reg1, slopes1, _ = ss.compute_commitment_dt_regression(
        "dss_sloreta", _varied_commit_records(), {"beta": [1]}, labels
    )
    reg2, slopes2, _ = ss.compute_commitment_dt_regression(
        "dss_sloreta", _varied_commit_records(), {"beta": [1, 2]}, labels
    )
    assert list(reg0.columns) == list(reg1.columns) == list(reg2.columns)
    assert list(slopes0.columns) == list(slopes1.columns)
    assert "q_fdr" not in reg1
    s = np.arange(6)
    expected = {1: 3.0 + 0.1 * s**2, 2: 0.5 + 0.2 * s}
    commit = slopes2.query("outcome == 'commit_level' and speed_scope == 'all'")
    for comp, vals in expected.items():
        got = commit.loc[commit["component"] == comp, "beta_log_dt"].to_numpy()
        assert got == pytest.approx(vals, abs=1e-10)
    p = {comp: stats.ttest_1samp(vals, 0.0).pvalue for comp, vals in expected.items()}
    lo, hi = sorted(p.values())
    holm = {comp: max(min(1.0, 2.0 * lo), p_c if p_c == hi else 0.0) for comp, p_c in p.items()}
    rows2 = reg2.query("outcome == 'commit_level' and speed_scope == 'all'").set_index("component")
    assert rows2["p"].to_dict() == pytest.approx(p, rel=1e-6)
    assert rows2["p_holm"].to_dict() == pytest.approx(holm, rel=1e-6)
    row1 = reg1.query("outcome == 'commit_level' and speed_scope == 'all'").iloc[0]
    assert row1["p_holm"] == row1["p"]
    assert row1["p"] == pytest.approx(p[1], rel=1e-6)
    diff = reg2.query("outcome == 'commit_minus_press' and speed_scope == 'all'")
    diff = diff.set_index("component")
    assert diff.loc[1, "mean_beta_log_dt"] == pytest.approx(np.mean(0.1 * s**2), abs=1e-10)
    assert diff.loc[1, "p"] == pytest.approx(stats.ttest_1samp(0.1 * s**2, 0.0).pvalue, rel=1e-6)
    assert diff.loc[1, "n_subjects"] == 6
    press = reg2.query("outcome == 'press_level' and speed_scope == 'all'").set_index("component")
    assert press.loc[1, "mean_beta_log_dt"] == pytest.approx(3.0, abs=1e-10)
    assert set(press["lock"]) == {"enter"}


def test_commitment_rise_by_matched_bins_exact() -> None:
    labels = {("beta", 1): "urgency"}
    records = _rise_records()
    _, _, bins = ss.compute_commitment_dt_regression("dss_sloreta", records, {"beta": [1]}, labels)
    pairs = set(zip(bins["lock"], bins["window"]))
    assert pairs == {("decision", "pre_500ms_minus_pre_go"), ("enter", "pre_500ms")}
    rise = bins.query("window == 'pre_500ms_minus_pre_go'")
    assert len(rise) == 2 * C.QUINTILE_COUNT * 2
    first = rise.query("subject == 'H01'").set_index(["bin", "speed"])
    cols = ["mean_score", "n_trials", "mean_dt_s"]
    assert tuple(first.loc[(1, "Fast"), cols]) == pytest.approx((4.68, 4, 0.66))
    assert tuple(first.loc[(1, "Slow"), cols]) == pytest.approx((3.68, 4, 0.66))
    assert tuple(first.loc[(5, "Slow"), cols]) == pytest.approx((2.4, 4, 1.3))
    # Same bins as the commitment-window table.
    single = [
        dict(
            subject=r["subject"],
            bands=r["bands"],
            trials=r["decision_trials"],
            times=r["decision_times"],
            scores=r["decision_scores"],
        )
        for r in records
    ]
    commit = ss.compute_fast_slow_bins("decision", single, {"beta": [1]}, labels)
    keys = ["subject", "bin", "speed", "n_trials", "mean_dt_s"]
    commit = commit.query("window == 'pre_500ms'")[keys].reset_index(drop=True)
    pd.testing.assert_frame_equal(rise[keys].reset_index(drop=True), commit)


def test_press_bins_follow_the_commitment_bins_by_trial_exact() -> None:
    """Press-locked trials take the bin of the same trial at estimated commitment.

    The decision lock lacks trial "tx" (Fast, 500 ms, outside the range Fast and Slow share);
    the enter lock lacks trial "t20" (Slow, 600 ms) and lists its trials in reverse order.
    The press score is 3 × decision time (s).
    """
    records = _rise_records()
    for rec in records:
        dec = rec["decision_trials"]
        extra = dec.iloc[[0]].assign(trial_id="tx", dt_ms=500.0)
        ent = pd.concat([dec, extra], ignore_index=True)
        ent = ent.loc[ent["trial_id"].ne("t20")].iloc[::-1].reset_index(drop=True)
        press = 3.0 * ent["dt_ms"].to_numpy() / 1000.0
        rec["enter_trials"] = ent
        rec["enter_scores"] = np.broadcast_to(press[None, :, None, None], (1, 40, 3, 1)).copy()
    labels = {("beta", 1): "urgency"}
    _, slopes, bins = ss.compute_commitment_dt_regression(
        "dss_sloreta", records, {"beta": [1]}, labels
    )
    press = bins.query("lock == 'enter'").set_index(["subject", "bin", "speed"])
    cols = ["mean_score", "n_trials", "mean_dt_s"]
    assert tuple(press.loc[("H01", 1, "Fast"), cols]) == pytest.approx((1.98, 4, 0.66))
    assert tuple(press.loc[("H01", 1, "Slow"), cols]) == pytest.approx((2.04, 3, 0.66))
    assert tuple(press.loc[("H02", 5, "Slow"), cols]) == pytest.approx((3.9, 4, 1.3))
    rise = bins.query("lock == 'decision'").set_index(["subject", "bin", "speed"])
    assert (press["mean_dt_s"] == rise["mean_dt_s"]).all()
    n_trials = slopes.query("speed_scope == 'all' and subject == 'H01'").set_index("outcome")
    assert n_trials["n_trials"].to_dict() == {
        "commit_level": 39,
        "pretoken_to_commit_rise": 40,
        "press_level": 39,
    }


def test_projected_variance_at_commitment_exact() -> None:
    evr = np.array([0.4, 0.2, 0.1, 0.05, 0.02])
    pvr = {lk: r * evr for lk, r in dict(go=0.5, decision=0.8, enter=1.0, feedback=0.2).items()}
    dat = dict(
        fit_evr=evr,
        replicated_mask=np.array([True, True, False, False]),
        projected_variance_ratio=pvr,
    )
    df = ss.summarize_projected_variance({"dss_sloreta": {"beta": dat}}, top_k=4)
    assert df.columns.tolist() == "cell band n_components ga_pvr ga_fit_evr ratio_to_fit".split()
    # Replicated PC1-PC2: fit 0.4 + 0.2 = 0.6; at commitment 0.8 × 0.6 = 0.48.
    assert df["n_components"].tolist() == [2]
    got = df[["ga_pvr", "ga_fit_evr", "ratio_to_fit"]].to_numpy()
    assert got == pytest.approx(np.array([[0.48, 0.6, 0.8]]), abs=1e-12)


def test_settings_layout_and_cli_analysis_routing(tmp_path: Path) -> None:
    base_txt = '[paths]\nbids_root = "bids"\nbehavior_root = "bids"\noutput_root = "steps"\n'
    ana_txt = '[analysis]\nanalysis_root = "ana"\ncells = ["dss_sloreta", "ica_lcmv"]\n'
    base_toml, ana_toml = tmp_path / "ss.toml", tmp_path / "ss_ana.toml"
    base_toml.write_text(base_txt, encoding="utf-8")
    ana_toml.write_text(base_txt + ana_txt + "shift_s = 0.1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="analysis"):
        StateSpaceConfig.from_toml(ana_toml)
    base, keys = StateSpaceConfig.from_toml(base_toml), {"analysis_root", "cells", "shift_s"}
    assert not any(hasattr(base, k) for k in keys) and not (keys & set(base.to_dict()))
    cfg, root = StateSpaceAnalysisConfig.from_toml(ana_toml), (tmp_path / "ana").resolve()
    assert cfg.state_space == base and cfg.resolved_analysis_root == root
    inputs = base.bids_root / "derivatives" / "state_space"
    for output in (inputs, inputs / "analysis", base.output_root / "analysis"):
        restricted = StateSpaceAnalysisConfig(base, analysis_root=output)
        with pytest.raises(ValueError, match="inside the state-space inputs"):
            _ = restricted.resolved_analysis_root
    assert cfg.cells == ("dss_sloreta", "ica_lcmv") and cfg.shift_s == pytest.approx(0.1)
    cfg_d = cfg.to_dict()
    assert cfg_d["state_space"] == base.to_dict() and cfg_d["analysis_root"] == str(root)
    assert tuple(cfg_d["cells"]) == cfg.cells and cfg_d["shift_s"] == 0.1
    assert list(map(shift_tag, (0.0, 0.1, -0.05))) == [None, "shift_plus100ms", "shift_minus50ms"]
    rob, lay = root / "robustness", StateSpaceAnalysisLayout(root)
    dirs = [lay.tables_dir(c, shift_s=s) for s in (0.0, 0.1) for c in cfg.cells]
    assert dirs == [
        root / "tables",
        rob / "ica_lcmv/tables",
        rob / "shift_plus100ms/tables",
        rob / "shift_plus100ms/ica_lcmv/tables",
    ]
    prov = [lay.provenance_layout([c], shift_s=0.1).output_root for c in cfg.cells]
    assert prov == [rob / "shift_plus100ms", rob / "shift_plus100ms/ica_lcmv"]
    parsed = build_parser().parse_args(
        ["--config", str(ana_toml), "state-space", "analyze", "--shift-s", "0.1"]
    )
    assert (parsed.domain, parsed.state_space_command) == ("state-space", "analyze")
    assert parsed.shift_s == pytest.approx(0.1)
