"""State-space statistics on one synthetic data set whose answers are known."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import sparse, stats

from meg_tokens.analysis import (
    evidence_regressors as ev,
    lateralization as lat,
    state_space_regional as reg,
    state_space_stats as ss,
    trials as tr_mod,
)
from meg_tokens.behavior.features import design_spd_at_decision
from meg_tokens.behavior.math.inference import (
    finite_mean,
    one_sample_array_statistics,
    one_sample_statistics,
)
from meg_tokens.behavior.math.probability import decisive_token_index
from meg_tokens.cli.main import build_parser
from meg_tokens.core import StateSpaceAnalysisConfig, constants as C
from meg_tokens.io import read_sentinel_signals, write_h5
from meg_tokens.meg.band_power import decimate_complete

N_SUB, S, CELL, REPLICATED = 8, np.arange(8), "dss_sloreta", {"beta": [1, 2, 3]}
TIMES = {"enter": np.linspace(-1.0, 0.0, 21), "decision": np.linspace(-0.8, 0.2, 11)}
TIMES["go"] = np.linspace(-0.5, -0.2, 4)
LOADINGS = {"beta": np.array([[0.9, 0.0, -0.4, 0.0], [0.9, 0.0, 0.4, 0.0], [0.0, 0.9, 0.0, 0.4]])}
SOURCES = {"beta": ["L_4_ROI-lh", "L_V1_ROI-lh", "R_4_ROI-rh", "R_V1_ROI-rh"]}
_TH = np.linspace(-np.pi, np.pi, TIMES["enter"].size)
_C1 = np.cos(_TH) - np.cos(_TH).mean()
_C1 /= np.linalg.norm(_C1)
_C2 = np.cos(2.0 * _TH) - np.cos(2.0 * _TH).mean()
_C2 = (_C2 - (_C2 @ _C1) * _C1) / np.linalg.norm(_C2 - (_C2 @ _C1) * _C1)


def records(rl_shift: float = 0.0) -> list[dict]:
    """Eight participants; 216 trials each (72 correct, 144 errors across 600 to 1100 ms).

    PC1 ("choice"): enter Right - Left = 4 + 0.2 s + 2 _C1; decision toward-chosen =
    (1 + 0.1 s)(log(dt) + offset * fast) + 1.5 - (0.8 + 0.02 s) against. PC2 ("urgency"):
    enter rise 2 + 0.02 s + (rl_shift + 0.02 (-1)^s) side + 0.01 (-1)^(s // 2) em;
    decision (3 + 0.1 s) log(dt) + (0.4 + 0.05 s) fast. PC3 ("evidence"): -ev_x + noise.
    """
    grid = [C.TASK_CONDITIONS, C.TRIAL_CLASSES, (1, 2), np.arange(600.0, 1200.0, 100.0)]
    names = ["condition", "trial_class_name", "choice_side", "dt_ms"]
    base = pd.MultiIndex.from_product(grid, names=names).to_frame(index=False)
    sets = ((True, 1.0), (False, -1.0), (False, 1.0))
    tr = pd.concat(
        [base.assign(isCorrect=ok, token_lead_at_decision_chosen=ld) for ok, ld in sets],
        ignore_index=True,
    ).assign(primary_analysis_eligible=True, motor_baseline_ms=200.0)
    tr["trial_id"] = tr.index.astype(str)
    tr["run"] = 1 + (tr["dt_ms"] >= 900.0).astype(int)
    side = np.where(tr["choice_side"].eq(1), 0.5, -0.5)
    em = tr["trial_class_name"].map({"easy": 1.0, "ambiguous": 0.0, "misleading": -1.0}).to_numpy()
    fast, log_dt = tr["condition"].eq("Fast").to_numpy(float), np.log(tr["dt_ms"].to_numpy() / 1e3)
    against = (~tr["isCorrect"] & tr["token_lead_at_decision_chosen"].lt(0)).to_numpy(float)
    t_e, out = TIMES["enter"], []
    for s in S:
        ev_x, ev_spd, ev_n = np.random.default_rng(s).standard_normal((3, len(tr)))
        off = 0.4 + 0.05 * s
        rise = 2.0 + 0.02 * s + (rl_shift + 0.02 * (-1) ** s) * side + 0.01 * (-1) ** (s // 2) * em
        ch = (1.0 + 0.1 * s) * (log_dt + off * fast) + 1.5 - (0.8 + 0.02 * s) * against
        sc = {lk: np.zeros((1, len(tr), t.size, 3)) for lk, t in TIMES.items()}
        sc["enter"][0, :, :, 0] = 0.5 * (-1) ** s * t_e + np.outer(2.0 * side, 2.0 + 0.1 * s + _C1)
        sc["enter"][0, :, :, 1] = np.outer(rise, t_e)
        sc["enter"][0, :, :, 2] = np.outer(0.5 * (-1) ** s + 0.02 * (-1) ** (s // 2) * side, t_e)
        sc["decision"][0, :, :, 0] = (ch * 2.0 * side)[:, None]
        sc["decision"][0, :, :, 1] = ((3.0 + 0.1 * s) * log_dt + off * fast)[:, None]
        sc["decision"][0, :, :, 2] = (-ev_x + (0.2 + 0.05 * s) * ev_n)[:, None]
        rec = {f"{lk}_{k}": v for lk in TIMES for k, v in (("trials", tr), ("times", TIMES[lk]))}
        rec.update({f"{lk}_scores": v for lk, v in sc.items()}, go_trial_ids=list(tr["trial_id"]))
        out.append(dict(rec, subject=f"H{s + 1:02d}", bands=["beta"], ev_x=ev_x, ev_spd=ev_spd))
    return out


def single_lock(recs: list[dict], lock: str) -> list[dict]:
    return [{**r, **{k: r[f"{lock}_{k}"] for k in ("trials", "times", "scores")}} for r in recs]


def _synthetic_lock_projections(recs: list[dict]) -> dict[str, dict[str, Any]]:
    tr, projs = recs[0]["enter_trials"], {}
    for lk in ("enter", "decision"):
        sl, p = single_lock(recs, lk), {"times": TIMES[lk]}
        for pre, qs in (
            ("class12", C.TWELVE_CONDITION_QUERIES),
            ("fit", C.FIT_GROUP_QUERIES),
            ("err_ch", C.ERROR_CHOSEN_SIDE_QUERIES),
        ):
            ms = [tr.eval(q).to_numpy() for q in qs.values()]
            p[f"{pre}_scores"] = np.stack([[r["scores"][0][m].mean(0) for m in ms] for r in sl])
            p[f"{pre}_counts"] = np.tile([int(m.sum()) for m in ms], (N_SUB, 1))
            p[f"{pre}_names"] = list(qs)
        projs[lk] = p
    return projs


def _synthetic_evidence_tables(
    recs: list[dict[str, Any]],
    tr: pd.DataFrame,
    tgts: pd.DataFrame,
    signs: dict[tuple[str, int], float],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    t_dec = TIMES["decision"]
    ev_mask = (t_dec >= C.EVIDENCE_WINDOW_S[0] - C.WINDOW_TOL_S) & (
        t_dec <= C.EVIDENCE_WINDOW_S[1] + C.WINDOW_TOL_S
    )
    t_ev = t_dec[ev_mask]
    level_ev = t_ev >= C.LEVEL_WINDOW_S[0] - C.WINDOW_TOL_S
    ev_keys, r2_rows, slope_rows = (("e_filt", "ev_x"), ("spd", "ev_spd")), [], []
    pc_bands = tgts["band"].to_numpy()
    for r in recs:
        y = r["decision_scores"][0, :, :2, :]
        mods = {
            n: np.broadcast_to(r[k][None, :, None, None], (2, len(tr), 2, 1)) for n, k in ev_keys
        }
        for m, res in ev.cv_r2_by_speed(y, mods, tr, C.EVIDENCE_SEED).items():
            b = tgts.assign(subject=r["subject"], model=m, window=C.EVIDENCE_MAIN_WINDOW)
            r2_rows.append(b.assign(lag_ms=np.nan, r2=res["nested"].mean(0)))
            r2_rows += [b.assign(lag_ms=lg * 50.0, r2=res["fixed"][lg].mean(0)) for lg in (0, 1)]
        y_ev = r["decision_scores"][0][:, ev_mask, :]
        regs_lag0 = {n: np.broadcast_to(r[k][:, None], (len(tr), t_ev.size)) for n, k in ev_keys}
        slope_rows.append(ev.subject_evidence_slopes(y_ev, pc_bands, regs_lag0, tr))
    ev_cv = ev.single_regressor_table(pd.concat(r2_rows, ignore_index=True), CELL, REPLICATED)
    ev_slopes, ev_curves = ev.evidence_slope_tables(
        slope_rows, tgts, t_ev, level_ev, REPLICATED, signs, CELL
    )
    return ev_cv, ev_slopes, ev_curves


def analysis_tables(rl_shift: float = 0.0) -> dict[str, Any]:
    """Tables and HDF5 payloads for PC1 ("choice"), PC2 ("urgency") and PC3 ("evidence")."""
    recs = records(rl_shift)
    tr, projs = recs[0]["enter_trials"], _synthetic_lock_projections(recs)
    ent, dec = projs["enter"], projs["decision"]
    c12 = {k.removeprefix("class12_"): ent[k] for k in ent if k.startswith("class12_")}
    c12["times"] = TIMES["enter"]
    urg = ss.evaluate_urgency_gate(CELL, {"beta": c12}, single_lock(recs, "enter"), REPLICATED)
    choice = ss.evaluate_choice_gate_terms({"beta": ent}, REPLICATED)
    signs = ss.compute_display_signs(urg, choice)
    cols = [
        "band",
        "component",
        "evr",
        "named",
        "matched_idx",
        "matched_abs_cos",
        "rank_shift",
    ]
    rep = pd.DataFrame([("beta", c, 0.3 / c, True, c, 1.0, 0) for c in (1, 2, 3)], columns=cols)
    anat, parcel = ss.compute_anatomical_loadings(CELL, LOADINGS, SOURCES, REPLICATED)
    roi_c = {("choice", "beta", "M1_S1"): np.stack([_C1 + (0.2 + 0.05 * s) * _C2 for s in S])}
    fs = ent["fit_scores"]
    rl_e = 0.5 * (fs[:, 0] + fs[:, 2] - fs[:, 1] - fs[:, 3])
    align = lat.pc_alignment_table(roi_c, {("choice", "beta"): rl_e}, REPLICATED, signs)
    t_cols = ["band", "target_type", "target"]
    tgts = pd.DataFrame([("beta", "component", c) for c in (1, 2, 3)], columns=t_cols)
    ev_cv, ev_slopes, ev_curves = _synthetic_evidence_tables(recs, tr, tgts, signs)
    naming = ss.build_naming_criteria(CELL, rep, anat, parcel, urg, choice, align, ev_slopes, signs)
    trials = ss.trial_scores(recs, {"beta": [2]}, signs, choice_components={"beta": [1]})
    urg_tr, ch_tr = trials.loc[trials["urgency"]], trials.loc[trials["choice"]]
    commit_reg, slopes = ss.compute_commitment_dt_regression(CELL, urg_tr)
    ch_reg, ch_slopes = ss.compute_commitment_dt_regression(CELL, ch_tr, toward_chosen=True)
    err_tbl, err_h5 = ss.compute_toward_chosen_errors(ch_tr, single_lock(recs, "decision"), signs)
    sep = ss.compute_separation_scaling({"beta": dec}, naming)
    # Fast and Slow condition means differ by 3 +/- 0.3 from 0 to 0.2 s only.
    t, fit = np.arange(-3, 5) / 10.0, np.zeros((12, 4, 8, 1))
    fit[:, :2, (t >= 0.0) & (t <= 0.2), 0] = 3.0 + np.linspace(-0.3, 0.3, 12)[:, None, None]
    proj = {"beta": {"times": t, "fit_scores": fit, "fit_names": list(C.FIT_GROUP_QUERIES)}}
    cl = ss.compute_lock_timecourse_clusters("decision", proj, {"beta": [1]}, n_permutations=200)
    dec_tr = [r["decision_trials"] for r in recs]
    paths_h5, paths_axes = ss.build_class_paths_3d(CELL, {"beta": dec}, dec_tr, naming, cl)
    return {
        "components/replication_summary": rep,
        "components/anatomical_loadings": anat,
        "components/parcel_loadings": parcel,
        "components/urgency_gate_slopes": urg,
        "components/naming_criteria": naming,
        "evidence_regressors/single_regressor_cv_r2": ev_cv,
        "evidence_regressors/evidence_slope_clusters": ev_slopes,
        "evidence_regressors/evidence_slope_curves": ev_curves,
        "lateralization/lateralization_vs_pc_corr": align,
        "timecourses/shared_quintile_fast_vs_slow": ss.compute_shared_quintile_fast_vs_slow(urg_tr),
        "timecourses/shared_quintile_fast_vs_slow_bins": ss.compute_fast_slow_bins(urg_tr),
        "timecourses/commit_level_vs_dt": commit_reg,
        "timecourses/commit_level_vs_dt_slopes": slopes,
        "timecourses/toward_chosen_commit_vs_dt": ch_reg,
        "timecourses/toward_chosen_commit_vs_dt_slopes": ch_slopes,
        "timecourses/toward_chosen_commit_dt_fifths": ss.toward_chosen_fifths(ch_tr),
        "timecourses/toward_chosen_errors": err_tbl,
        "timecourses/toward_chosen_error_curves.h5": err_h5,
        "timecourses/separation_scaling": sep,
        "trajectories/class_paths_3d_axes": paths_axes,
        "trajectories/class_paths_3d.h5": paths_h5,
        **{f"timecourses/lock-{lk}_clusters": cl for lk in ("decision", *C.QUINTILE_LOCKS)},
    }


@pytest.mark.parametrize(("rl_shift", "pc2_status"), [(0.0, "primary"), (1.5, "gate_unmet")])
def test_naming_assigns_planted_passers(rl_shift: float, pc2_status: str):
    tables = analysis_tables(rl_shift)
    urg = tables["components/urgency_gate_slopes"].query("component == 2")
    urg = urg.set_index("contrast_or_class")
    for label, diffs in (
        ("right_minus_left", rl_shift + 0.02 * (-1.0) ** S),
        ("easy_minus_misleading", 0.02 * (-1.0) ** (S // 2)),
    ):
        half = stats.t.ppf(0.95, N_SUB - 1) * diffs.std(ddof=1) / np.sqrt(N_SUB)
        exp = (abs(diffs.mean()) + half) / (2.0 + 0.02 * S.mean())
        assert urg.loc[label, "ci90_max_abs_over_rise"] == pytest.approx(exp, abs=1e-9)
    assert urg.loc["min_abs_t", "passed"]
    ev_cl = tables["evidence_regressors/evidence_slope_clusters"].query(
        "window == @C.EVIDENCE_MAIN_WINDOW and scope == 'all' and component == 3"
        " and regressor == 'e_filt_spatial' and passed"
    )
    assert not ev_cl.empty
    assert ev_cl["mean_slope"].lt(0).all() and ev_cl["cluster_mass"].lt(0).all()
    naming = tables["components/naming_criteria"]
    for label, expected in (
        ("choice", ["primary", "gate_unmet", "gate_unmet"]),
        ("urgency", ["gate_unmet", pc2_status, "gate_unmet"]),
        ("evidence", ["gate_unmet", "gate_unmet", "primary"]),
    ):
        assert naming.query("candidate_label == @label")["gate_status"].tolist() == expected


def test_fast_minus_slow_slopes_and_toward_chosen_exact():
    tables, offsets, betas = analysis_tables(), 0.4 + 0.05 * S, 3.0 + 0.1 * S
    fs = tables["timecourses/shared_quintile_fast_vs_slow"].iloc[0]
    assert (fs["window"], fs["n_subjects"]) == ("pre_500ms", N_SUB)
    p_fs, p_b = (stats.ttest_1samp(x, 0.0).pvalue for x in (offsets, betas))
    assert [fs["mean_diff"], fs["p"]] == pytest.approx([offsets.mean(), p_fs], rel=1e-6)
    commit_reg = tables["timecourses/commit_level_vs_dt"].query("speed_scope == 'all'")
    commit_reg, b = commit_reg.set_index("outcome"), betas.mean()
    outcomes = ["commit_level", "pretoken_to_commit_rise", "press_level", "commit_minus_press"]
    assert commit_reg.loc[outcomes, "mean_beta_log_dt"].tolist() == pytest.approx(
        [b, b, 0.0, b], abs=1e-9
    )
    assert commit_reg.loc["commit_level", "p"] == pytest.approx(p_b, rel=1e-6)
    assert set(tables["timecourses/commit_level_vs_dt_slopes"]["n_trials"]) == {216, 108}
    ch = tables["timecourses/toward_chosen_commit_vs_dt"].query("speed_scope == 'all'")
    ch, cb = ch.set_index("outcome"), (1.0 + 0.1 * S).mean()
    ch_out = ["commit_level", "press_level", "commit_minus_press"]
    assert ch.loc[ch_out, "mean_beta_log_dt"].tolist() == pytest.approx([cb, 0.0, cb], abs=1e-9)
    err = tables["timecourses/toward_chosen_errors"].set_index("set_or_contrast")
    diffs = -(0.8 + 0.02 * S)
    row = err.loc["evidence_against_choice_minus_correct"]
    p_err = stats.ttest_1samp(diffs, 0.0).pvalue
    assert [row["mean"], row["p"]] == pytest.approx([diffs.mean(), p_err], rel=1e-6)
    assert err.loc["evidence_against_choice", "median_dt_s"] == pytest.approx(0.85, abs=1e-9)
    h5 = tables["timecourses/toward_chosen_error_curves.h5"]["beta/pc1"]
    diff_c = h5["curve_evidence_against_choice"] - h5["curve_correct"]
    assert diff_c == pytest.approx(diffs[:, None], abs=1e-9)


def test_evidence_cv_r2_and_lateralization_exact():
    tables, rec = analysis_tables(), records()[0]
    tr = rec["decision_trials"]
    x, y = rec["ev_x"][None, :, None, None], (2.0 * rec["ev_x"] + 1.0)[:, None, None]
    r2_e = ev.cv_r2_by_speed(y, {"e": x}, tr, C.EVIDENCE_SEED)["e"]
    assert r2_e["nested"] == pytest.approx(1.0, abs=1e-12)
    cv = tables["evidence_regressors/single_regressor_cv_r2"].query("lag_mode == 'nested'")
    pc3_e = cv.query("component == 3 and regressor == 'e_filt_spatial'").iloc[0]
    assert pc3_e["mean_cv_r2"] > 0.7 and pc3_e["passed"]
    assert not cv.loc[cv.index != pc3_e.name, "passed"].any()
    log_dt = np.log(tr["dt_ms"].to_numpy() / 1e3)
    centered = log_dt - log_dt.mean()
    contra, ipsi = -2.0 + 1.5 * centered, -0.5 + 0.5 * centered
    sides = tr["choice_side"].to_numpy()
    pwr = np.zeros((len(tr), 4, 2))
    pwr[:, 0, :] = np.where(sides == 1, contra, ipsi)[:, None]
    pwr[:, 2, :] = np.where(sides == 1, ipsi, contra)[:, None]
    meas = lat.hemisphere_measures(pwr[:, :, 0], sides)
    assert meas["contra_minus_ipsi"][:, 0].mean() == pytest.approx(-1.5, abs=1e-12)
    spd = tr["condition"].eq("Slow").to_numpy(int)
    c_i = lat.hemisphere_lateralization(lat.pair_difference(pwr), sides, spd, 2)
    assert c_i[:, 0, 0] == pytest.approx([-1.5, -1.5], abs=1e-12)
    y_dt = np.column_stack([meas[k][:, 0] for k in ("contra", "ipsi", "contra_minus_ipsi")])
    got = lat.fit_log_dt_slope(y_dt, tr, include_speed=True, include_side=True)
    assert got == pytest.approx([1.5, 0.5, 1.0], abs=1e-9)
    y_nan = np.vstack([np.full((1, 3), np.nan), y_dt[1:]])
    got_nan = lat.fit_log_dt_slope(y_nan, tr, include_speed=True, include_side=True)
    assert got_nan == pytest.approx([1.5, 0.5, 1.0], abs=1e-9)
    align = tables["lateralization/lateralization_vs_pc_corr"].query("component == 1").iloc[0]
    exp_r = np.tanh(np.arctanh(1.0 / np.sqrt(1.0 + (0.2 + 0.05 * S) ** 2)).mean())
    assert align["mean_r"] == pytest.approx(exp_r, abs=1e-9) and align["q_fdr"] < 0.05
    t_r = np.linspace(-0.5, 0.0, 6)
    ramp = (t_r[None, :] >= t_r[1:5, None]).astype(float)
    lat_r = {("beta", "decision", "choice"): np.broadcast_to(ramp[:, None, :, None], (4, 2, 6, 1))}
    dt_r = pd.Series(np.arange(4.0), index=[f"H0{i}" for i in range(1, 5)])
    roi_s, half_s = lat.roi_summary_table(
        lat_r, {"decision": t_r}, {"M1_S1": np.array([0])}, dt_r, np.random.SeedSequence(0), 1
    )
    bal = roi_s.query("contrast == 'balanced_vs_zero'").iloc[0]
    assert bal["half_peak_dt_spearman_r"] == pytest.approx(1.0)
    assert half_s["subject"].tolist() == dt_r.index.tolist()
    assert half_s["half_peak_s"].to_numpy() == pytest.approx(t_r[1:5])
    assert half_s["mean_dt_s"].to_numpy() == pytest.approx(dt_r.to_numpy())
    t_hi = np.arange(60, dtype=float)
    raw_dec = np.stack([np.sin(0.1 * t_hi), np.cos(0.1 * t_hi)], axis=0)[:, None, :]
    raw_dec[1, 0, 50] = np.nan
    dec_out, dropped = decimate_complete(raw_dec, factor=6)
    assert dropped.tolist() == [False, True]
    assert np.isfinite(dec_out[0]).all() and np.isnan(dec_out[1]).all()
    assert dec_out[0] == pytest.approx(decimate_complete(raw_dec[:1], factor=6)[0][0])


def test_separation_scaling_and_class_paths_3d_exact():
    tables = analysis_tables()
    q = "level_band == 'beta' and level_component == 2 and separation_component == 1"
    sep = tables["timecourses/separation_scaling"].query(q).iloc[0]
    exp = 2.0 + 0.2 * S
    assert sep["mean_slope"] == pytest.approx(exp.mean(), abs=1e-9) and sep["q_fdr"] < 0.05
    axes = tables["trajectories/class_paths_3d_axes"].iloc[0]
    cols = ["band", "urgency_component", "choice_component", "third_component"]
    assert axes[cols].tolist() == ["beta", 2, 1, 3]
    h5 = tables["trajectories/class_paths_3d.h5"]["beta"]
    assert h5["paths"].shape == (6, TIMES["decision"].size, 3)
    assert not h5["first_token_clipped"].any()


def test_cluster_found_where_fast_and_slow_differ():
    out = analysis_tables()["timecourses/lock-decision_clusters"]
    row = out.query("contrast == 'fast_minus_slow'").iloc[0]
    assert (row["t_start_s"], row["t_end_s"]) == pytest.approx((0.0, 0.2), abs=1e-12)
    assert row["mean_diff"] == pytest.approx(3.0) and row["q_fdr"] < 0.05


def test_settings_and_command_line(tmp_path: Path):
    toml = tmp_path / "ss.toml"
    paths = '[paths]\nbids_root = "b"\nbehavior_root = "b"\noutput_root = "steps"\n'
    toml.write_text(paths + '[analysis]\nanalysis_root = "ana"\nshift_s = 0.1\n', encoding="utf-8")
    cfg = StateSpaceAnalysisConfig.from_toml(toml)
    assert cfg.resolved_analysis_root == (tmp_path / "ana").resolve() and cfg.shift_s == 0.1
    inputs = cfg.state_space.bids_root / "derivatives" / "state_space"
    with pytest.raises(ValueError, match="inside the state-space inputs"):
        _ = StateSpaceAnalysisConfig(cfg.state_space, analysis_root=inputs).resolved_analysis_root
    args = build_parser().parse_args(["--config", str(toml), "state-space", "analyze"])
    assert (args.domain, args.state_space_command) == ("state-space", "analyze")
    s_args = build_parser().parse_args(["--config", str(toml), "state-space", "sentinels"])
    assert (s_args.domain, s_args.state_space_command) == ("state-space", "sentinels")


def _geometry_fixture_tables(subs: list[str]) -> dict[str, Any]:
    naming = pd.DataFrame(
        [("beta", 1, "choice", "primary"), ("beta", 3, "evidence", "primary")],
        columns=["band", "component", "candidate_label", "gate_status"],
    )
    motor_ms = {sub: 200.0 + 40.0 * s for s, sub in enumerate(subs)}
    commit = np.array([-motor_ms[sub] / 1000.0 for sub in subs])
    t, st = np.linspace(-0.5, 0.2, 8), np.linspace(-0.45, 0.15, 7)
    turn = np.broadcast_to((commit + 0.10)[:, None], (N_SUB, 4)).copy()
    turn[0, :] = -0.90
    sp_tc = np.zeros((N_SUB, 4, st.size))
    sp_tc[:, :2, 2:5] = 2.0 + 0.05 * S[:, None, None]
    cm = {"speed_timecourse_sigma25ms": sp_tc}
    for tag in ("sigma25ms", "sigma10ms", "sigma50ms", "wide"):
        cm[f"turn_time_hinge_{tag}"], cm[f"turn_r2_hinge_{tag}"] = turn, np.full((N_SUB, 4), 0.9)
    a_sp = np.zeros((N_SUB, 4))
    a_sp[:, :2] = 2.0 + 0.05 * S[:, None]
    for tag in ("sigma25ms", "sigma10ms", "sigma50ms"):
        for mn in ("mean", "peak", "peak_time", "auc"):
            cm[f"speed_{mn}_{tag}"] = a_sp
    pm = {}
    for pn, _, _ in C.GEOMETRY_PAIR_SPECS:
        v = 3.0 if pn == "fast_vs_slow" else 1.0
        pm[pn] = {
            "cv_separation_sq": np.full((N_SUB, t.size), v) + 0.05 * S[:, None],
            "centroid_auc": np.full(N_SUB, v) + 0.05 * S,
            "centroid_peak": np.full(N_SUB, v) + 0.05 * S,
            "centroid_peak_time": np.zeros(N_SUB),
            "equal_n_speed_a": np.full((N_SUB, st.size), 2.0),
            "equal_n_speed_b": np.zeros((N_SUB, st.size)),
            "cv_speed_sq_a": np.full((N_SUB, st.size), 2.0),
            "cv_speed_sq_b": np.zeros((N_SUB, st.size)),
        }
    g_b = {
        "subjects": subs,
        "groups": list(C.FIT_GROUP_QUERIES),
        "times": t,
        "speed_times": st,
        "condition_metrics": {k: cm for k in ("top4", "pc1", "pc2", "pc3")},
        "pair_metrics": {k: pm for k in ("top4", "pc1", "pc2", "pc3")},
    }
    g0 = ss.compute_geometry_stats(
        {"beta": g_b}, REPLICATED, motor_ms, naming, n_permutations=40
    )
    out: dict[str, Any] = {f"geometry_stats/{k}": v for k, v in g0.items()}
    ent = single_lock(records(), "enter")
    out["geometry_stats/familywise_separation_auc"] = ss.compute_familywise_separation_auc(
        ent, ["beta"], REPLICATED, n_permutations=20
    )
    return out


def _regional_power_fixture_tables(subs: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    srcs, adj = (
        ["L_4_ROI-lh", "L_FOP4_ROI-lh", "R_4_ROI-rh", "R_FOP4_ROI-rh"],
        sparse.eye(4, format="csr"),
    )
    first = {sub: ("fast" if i < 3 else "slow") for i, sub in enumerate(subs)}
    rows, sub_a, cond_a, ngo = [], [], [], []
    for i, sub in enumerate(subs):
        diff_s = 0.40 + 0.80 * (0.5 if i < 3 else -0.5)
        for c_i, cond in enumerate(C.TASK_CONDITIONS):
            for r_i in range(2):
                val = (diff_s if c_i == 0 else 0.0) + (0.04 if r_i == 0 else -0.04)
                rows.append(np.full((1, 4), 10.0**val))
                sub_a.append(sub)
                cond_a.append(cond)
                ngo.append(5 if (i == 0 and c_i == 0 and r_i == 1) else 20)
    rb = {
        "b_run_linear": np.stack(rows),
        "subject": np.array(sub_a),
        "condition": np.array(cond_a),
        "n_go_trials": np.array(ngo),
        "bands": np.array(["beta"]),
        "sources": np.array(srcs),
    }
    comp = {"beta": np.array([[0.5, 0.5, 0.5, 0.5]])}
    t_in = (rb, comp, {"beta": srcs}, {"beta": [1]}, {("beta", 1): -1.0}, first, adj)
    out.update({f"tonic/{k}": v for k, v in reg.tonic_baseline_tables(*t_in).items()})
    t_fb, t_dt = np.round(np.linspace(-0.5, 1.5, 21), 4), np.round(np.linspace(-1.0, 0.0, 11), 4)
    w_cl = (t_fb >= 0.0) & (t_fb <= 1.0)
    n_rf, n_re = len(reg.rois_360(srcs, frontal_theta=True)), len(reg.rois_360(srcs))
    b_fb = {
        "x6_adj": np.full((N_SUB, int(w_cl.sum()), 4), 1.5) + 0.1 * S[:, None, None],
        "x2_adj": np.full((N_SUB, int(w_cl.sum()), 4), 0.8) + 0.1 * S[:, None, None],
        "roi_x6_unadj": np.full((N_SUB, t_fb.size, n_rf), 1.5) + 0.1 * S[:, None, None],
        "roi_x6_adj": np.full((N_SUB, t_fb.size, n_rf), 1.5) + 0.1 * S[:, None, None],
        "roi_x2_unadj": np.full((N_SUB, t_fb.size, n_rf), 0.8) + 0.1 * S[:, None, None],
        "roi_x2_adj": np.full((N_SUB, t_fb.size, n_rf), 0.8) + 0.1 * S[:, None, None],
        "pc_ec": np.stack([np.ones((N_SUB, t_fb.size, 3)), np.zeros((N_SUB, t_fb.size, 3))], 1),
    }
    fb_s = {
        k: np.full((N_SUB, 4), 0.1) + 0.02 * S[:, None] for k in ("error_minus_correct", "beta_spd")
    }
    signs = {("beta", c): 1.0 for c in (1, 2, 3)}
    fb_t = reg.feedback_tables({"beta": b_fb}, fb_s, t_fb, srcs, REPLICATED, signs, adj, "dss")
    out.update({f"feedback/{k}": v for k, v in fb_t.items()})
    dt_a = np.full((N_SUB, t_dt.size, 4), 1.2) + 0.1 * S[:, None, None]
    dt_t = reg.prepress_dt_tables({"beta": dt_a}, t_dt, srcs, adj)
    out.update({f"prepress_dt/regional_logdt_{k}": v for k, v in dt_t.items()})
    b_dc = {
        "adj_3d": np.full((N_SUB, t_dt.size, 4), 2.0) + 0.1 * S[:, None, None],
        "adj_map": np.full((N_SUB, 4), 2.0) + 0.1 * S[:, None],
        "roi_curves": {
            k: np.full((N_SUB, t_dt.size, n_re), 2.0) for k in reg.DECISIVE_CONTRAST_KEYS
        },
        "roi_scalars": {
            k: np.full((N_SUB, n_re), 2.0) + 0.1 * S[:, None] for k in reg.DECISIVE_CONTRAST_KEYS
        },
    }
    cnt = pd.DataFrame(
        {"subject": subs, "usable": True, "n_err": 12, "n_cor": 20, "settled_excluded": 2}
    )
    dec_t = reg.decisive_token_tables({"beta": b_dc}, cnt, t_dt, srcs, adj)
    out.update({f"prepress_dt/decisive_token_slow_errors_{k}": v for k, v in dec_t.items()})
    return out


def regional_tables() -> dict[str, Any]:
    """Planted geometry, tonic, feedback, pre-press DT, and decisive-token tables."""
    subs = [f"H{s + 1:02d}" for s in S]
    return {**_geometry_fixture_tables(subs), **_regional_power_fixture_tables(subs)}


def test_geometry_and_tonic_tables_exact():
    tbls = regional_tables()
    q_vc = "space == 'top4' and window_tag == 'narrow' and sigma_ms == 25.0"
    vc = tbls["geometry_stats/turn_time_vs_commitment"].query(q_vc).iloc[0]
    assert vc["frac_boundary"] == pytest.approx(1.0 / N_SUB)
    q_sc = (
        "space == 'top4' and sigma_ms == 25.0 and scalar_metric == 'auc' "
        "and contrast == 'fast_minus_slow'"
    )
    sc = tbls["geometry_stats/speed_scalars"].query(q_sc).iloc[0]
    assert sc["mean_diff"] == pytest.approx((2.0 + 0.05 * S).mean(), rel=1e-6)
    fw = tbls["geometry_stats/familywise_separation_auc"]
    assert (
        set(fw["contrast"]) == {"fast_vs_slow", "right_vs_left"} and (fw["n_replicated"] == 3).all()
    )
    r_op = (
        tbls["tonic/rois"]
        .query("filter_mode == 'all_runs' and roi_group == 'operculum_control'")
        .iloc[0]
    )
    assert r_op["mean_diff_log10"] == pytest.approx(0.30, abs=1e-9)
    assert r_op["order_adj_mean"] == pytest.approx(0.40, abs=1e-9)
    pc = tbls["tonic/pcs"].query("filter_mode == 'all_runs' and component == 1").iloc[0]
    assert pc["order_adj_mean"] == pytest.approx(-8.0, abs=1e-6)
    assert set(tbls["tonic/subjects"]["target_type"]) == {"roi", "pc"}
    assert decisive_token_index([1] * 8 + [2] * 7) == 8


def test_feedback_prepress_decisive_and_sentinels_exact(tmp_path: Path):
    srcs = ["L_4_ROI-lh", "L_a24_ROI-lh", "R_4_ROI-rh", "R_a24_ROI-rh"]
    rois_fb, rois_en = reg.rois_360(srcs, frontal_theta=True), reg.rois_360(srcs)
    tr = records()[0]["enter_trials"].copy().assign(run=1, nTrialIndex=np.arange(1, 217))
    tr["spd"] = np.linspace(0.55, 0.95, len(tr))
    tr["design_time_alignment_valid"], tr["token_log_short"] = True, False
    tr["token_directions"] = "111111112222222"
    t_fb, rng = np.round(np.linspace(-0.5, 1.5, 21), 4), np.random.default_rng(7)
    is_err = (~tr["isCorrect"].astype(bool)).to_numpy(float)
    veog = (1.0 * is_err + rng.normal(0, 0.3, len(tr)))[:, None] * np.ones((1, t_fb.size))
    heog, z = rng.normal(0, 0.3, (len(tr), t_fb.size)), np.zeros_like(veog)
    sents = {"veog": veog, "heog": heog, "rim_65_100": z, "rim_110_140": z}
    spd = tr["spd"].to_numpy(float)
    y_fb = 1.5 * is_err + 2.0 * np.abs(veog[:, 0]) + 0.8 * spd * is_err
    pwr = np.broadcast_to(y_fb[:, None, None], (len(tr), 4, t_fb.size))
    prep = reg.subject_feedback_prep(tr, t_fb, sents, spd)
    fb = reg.subject_feedback_band(pwr, prep, rois_fb, (np.eye(4)[:1], np.zeros(4), [0, 1, 2, 3]))
    assert np.nanmean(fb["x6_adj"]) == pytest.approx(1.5 + 0.8 * spd[is_err == 1].mean(), abs=0.15)
    assert np.nanmean(fb["x2_adj"]) == pytest.approx(0.8, abs=1e-4)
    t_en = np.round(np.linspace(-1.0, 1.0, 201), 4)
    y_dt = 1.2 * np.log(tr["dt_ms"].to_numpy(float) / 1e3) + 0.5 * tr["condition"].eq("Fast")
    p_en = np.broadcast_to(y_dt.to_numpy()[:, None, None], (len(tr), 4, t_en.size))
    assert reg.subject_prepress_dt_band(
        p_en, t_en, tr.query(C.SLOPE_TRIAL_QUERY)
    ) == pytest.approx(1.2, abs=1e-4)
    tt = [[200.0 * k for k in range(1, 16)] for _ in range(len(tr))]
    sbeh = {
        (C.SLOW_CONDITION, 1): pd.DataFrame(
            {"nTrialIndex": tr["nTrialIndex"], "tTime": tt, "tEnterTarget": 1200.0}
        )
    }
    s_en = {k: np.zeros((len(tr), t_en.size)) for k in C.SENTINEL_NAMES}
    dprep = reg.subject_decisive_prep(tr, t_en, s_en, sbeh)
    assert dprep["usable"] and dprep["settled_excluded"] == 0
    p_d = np.broadcast_to((2.0 * is_err)[:, None, None], (len(tr), 4, t_en.size))
    db = reg.subject_decisive_band(p_d, t_en, dprep, rois_en)
    assert np.nanmean(db["adj_map"]) == pytest.approx(2.0, abs=1e-4)
    s_path, z2 = tmp_path / "sent.h5", np.ones((2, 3))
    s_d = {"trial_id": np.array(["a", "b"], "S"), **{k: z2 for k in C.SENTINEL_NAMES}}
    write_h5(s_path, {"feedback": s_d}, {})
    assert read_sentinel_signals(s_path, "feedback", ["a", "b"])["veog"].shape == (2, 3)
    with pytest.raises(ValueError, match="trial_id mismatch"):
        read_sentinel_signals(s_path, "feedback", ["a", "c"])


def test_commit_scalars_and_spd_at_shift_exact():
    dirs_15 = "111111112222222"
    logged_tt = [200.0 * k + 14.0 for k in range(1, 16)]
    sp_2 = design_spd_at_decision(dirs_15, target=1, n_tokens_at_decision=2)
    sp_3 = design_spd_at_decision(dirs_15, target=1, n_tokens_at_decision=3)
    assert sp_2 != sp_3
    c_tr = pd.DataFrame(
        {
            "condition": [C.FAST_CONDITION, C.SLOW_CONDITION, C.FAST_CONDITION],
            "run": [1, 1, 2],
            "nTrialIndex": [1, 1, 99],
            "nCorrectChoice": [1, 2, 1],
            "choice_side": [1, 1, 2],
            "motor_baseline_ms": [200.0, 200.0, 200.0],
            "token_directions": [dirs_15, dirs_15, dirs_15],
            "urgency_filtered_evidence_at_decision": [0.4, 0.6, 0.2],
            "urgency_logodds_filtered_evidence_at_decision": [0.3, 0.5, 0.1],
            "spd": [sp_2, sp_2, 0.6],
        }
    )
    beh_sh = {
        (C.FAST_CONDITION, 1): pd.DataFrame(
            {"nTrialIndex": [1], "tTime": [logged_tt], "tEnterTarget": [700.0]}
        ),
        (C.SLOW_CONDITION, 1): pd.DataFrame(
            {"nTrialIndex": [1], "tTime": [logged_tt], "tEnterTarget": [720.0]}
        ),
    }
    assert tr_mod.spd_at_shift(c_tr, beh_sh, shift_s=0.0)[:2] == pytest.approx([sp_2, sp_2])
    assert np.isnan(tr_mod.spd_at_shift(c_tr, beh_sh, shift_s=0.0)[2])
    sc0 = ev.commit_scalars(c_tr)
    assert sc0["e_filt"] == pytest.approx([0.4, -0.6, 0.2])
    assert sc0["e_logodds"] == pytest.approx([0.3, -0.5, 0.1])
    assert sc0["spd"] == pytest.approx([sp_2 - 0.5, sp_2 - 0.5, -0.1])
    e_arr, l_arr = np.zeros((3, 20), dtype=float), np.zeros((3, 20), dtype=float)
    e_arr[0, 12], l_arr[0, 13] = 0.7, 0.5
    e_arr[1, 15], l_arr[1, 16] = 0.4, 0.2
    lat_sh = {
        "urgency_filtered_evidence_correct": e_arr,
        "urgency_logodds_filtered_evidence_correct": l_arr,
        "urgency_commit_index": np.array([2, 5, -1]),
        "urgency_logodds_commit_index": np.array([3, 6, -1]),
    }
    sc1 = ev.commit_scalars(c_tr, latents=lat_sh, behavior_by_run=beh_sh, shift_s=0.1)
    assert sc1["e_filt"][:2] == pytest.approx([0.7, -0.4])
    assert sc1["e_logodds"][:2] == pytest.approx([0.5, -0.2])
    assert sc1["spd"][:2] == pytest.approx([sp_2 - 0.5, sp_3 - 0.5])
    assert all(np.isnan(sc1[k][2]) for k in ("e_filt", "e_logodds", "spd"))
    c_tr_na = c_tr.assign(choice_side=[1.0, 1.0, np.nan], spd=[sp_2, sp_2, np.nan])
    raw0 = ev.commit_scalars(c_tr_na, spatial=False)["spd"]
    assert raw0[:2] == pytest.approx([sp_2, sp_2]) and np.isnan(raw0[2])
    raw1 = tr_mod.spd_at_shift(c_tr_na, beh_sh, shift_s=0.1)
    assert raw1[:2] == pytest.approx([sp_2, sp_3]) and np.isnan(raw1[2])


def test_tonic_missing_run_and_one_sample_array_exact():
    t_subs = [f"H{s + 1:02d}" for s in S]
    t_srcs = ["L_4_ROI-lh", "L_FOP4_ROI-lh", "R_4_ROI-rh", "R_FOP4_ROI-rh"]
    t_first = {sub: ("fast" if i < 4 else "slow") for i, sub in enumerate(t_subs)}
    t_rows, t_sub_a, t_cond_a, t_ngo = [], [], [], []
    for i, sub in enumerate(t_subs):
        sign_i = 0.10 * (1.0 if i % 2 == 0 else -1.0)
        for cond in C.TASK_CONDITIONS:
            for r_i in range(2):
                null_v = (sign_i if cond == C.FAST_CONDITION else 0.0) + (
                    0.04 if r_i == 0 else -0.04
                )
                row_vals = np.array([null_v, 0.0, 0.0, 0.0], dtype=float)
                if i == 0 and cond == C.FAST_CONDITION and r_i == 0:
                    row_vals[0] = np.nan
                t_rows.append(np.power(10.0, row_vals)[None, :])
                t_sub_a.append(sub)
                t_cond_a.append(cond)
                t_ngo.append(20)
    rb_nan = {
        "b_run_linear": np.stack(t_rows),
        "subject": np.array(t_sub_a),
        "condition": np.array(t_cond_a),
        "n_go_trials": np.array(t_ngo),
        "bands": np.array(["beta"]),
        "sources": np.array(t_srcs),
    }
    nan_tbl = reg.tonic_baseline_tables(
        run_baselines=rb_nan,
        components={"beta": np.array([[0.5, 0.5, 0.5, 0.5]])},
        sources_by_band={"beta": t_srcs},
        replicated={"beta": []},
        display_signs={},
        first_condition=t_first,
        adj_360=sparse.eye(4, format="csr"),
    )["regions"]
    null_row = nan_tbl.query("filter_mode == 'all_runs' and target == 'L_4_ROI-lh'").iloc[0]
    assert int(null_row["n_subjects"]) == N_SUB - 1
    assert float(null_row["p_run_perm"]) > 0.1

    mat = np.array(
        [
            [1.0, np.nan, 2.0, np.nan, 3.0],
            [2.0, 4.0, np.nan, np.nan, 3.0],
            [4.0, 6.0, np.nan, np.nan, 3.0],
            [5.0, 8.0, np.nan, np.nan, 3.0],
        ],
        dtype=float,
    )
    arr_st = one_sample_array_statistics(mat)
    for col_idx in range(mat.shape[1]):
        scalar_st = one_sample_statistics(mat[:, col_idx])
        assert int(arr_st["n_subjects"][col_idx]) == scalar_st["n_subjects"]
        for key in ("mean", "ci95_low", "ci95_high", "t", "p", "df", "cohens_dz"):
            v_arr, v_sc = float(arr_st[key][col_idx]), float(scalar_st[key])
            if np.isnan(v_sc):
                assert np.isnan(v_arr)
            else:
                assert v_arr == pytest.approx(v_sc, rel=1e-12, abs=1e-12)


def test_finite_mean_fold_groups_evidence_slopes_and_pre_movement_choice():
    arr = np.array([[1.0, np.nan], [3.0, np.nan]], dtype=float)
    got = finite_mean(arr, axis=0)
    assert got[0] == pytest.approx(2.0) and np.isnan(got[1])

    rng = np.random.default_rng(7)
    n_tr, n_t = 40, 4
    tr = pd.DataFrame(
        {
            "condition": ["Fast"] * 20 + ["Slow"] * 20,
            "trial_class_name": ["easy"] * 18 + ["misleading"] * 2 + ["easy"] * 20,
            "choice_side": ([1, 2] * 9) + [1, 1] + ([1, 2] * 10),
        }
    )
    fg = pd.DataFrame(ev.fold_group_sizes(tr)).set_index("speed")
    assert int(fg.loc["Fast", "min_stratum_n"]) == 2
    assert int(fg.loc["Fast", "n_strata_lt_outer"]) == 1
    assert int(fg.loc["Slow", "min_stratum_n"]) == 10

    sig = rng.standard_normal((n_tr, n_t))
    chosen = tr["choice_side"].eq(1).to_numpy(float)
    fast = tr["condition"].eq("Fast").to_numpy(float)
    y_true = 2.5 * sig + 10.0 * chosen[:, None] + 4.0 * fast[:, None]
    y_pcs = np.stack([y_true, y_true], axis=-1)
    y_pcs[0, :, 0] = np.nan
    slopes = ev.subject_evidence_slopes(
        y_pcs, np.array(["theta", "beta"]), {"e_filt": sig, "spd": sig}, tr
    )
    for scope in C.EVIDENCE_SLOPE_SCOPES:
        assert slopes[(scope, "e_filt")][:, 0] == pytest.approx(2.5, abs=1e-10)
        assert slopes[(scope, "e_filt")][:, 1] == pytest.approx(2.5, abs=1e-10)

    recs = records()
    projs = _synthetic_lock_projections(recs)
    main_ch = ss.evaluate_choice_gate_terms({"beta": projs["enter"]}, REPLICATED)
    pre_ch = ss.evaluate_choice_pre_movement_terms(
        {"beta": projs["enter"]}, {"beta": projs["decision"]}, REPLICATED, main_ch
    )
    assert set(pre_ch["lock"]) == {"enter", "decision"}
    assert set(pre_ch["window_s"]) == {"-0.50,-0.15", "-0.50,+0.00"}
    pc1 = pre_ch.query("component == 1")
    assert pc1["main_choice_rl_pass"].all() and pc1["choice_rl_pass"].all()
    assert pc1["main_choice_err_ch_pass"].all() and pc1["choice_err_ch_pass"].all()
