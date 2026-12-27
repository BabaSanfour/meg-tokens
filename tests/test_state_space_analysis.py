"""State-space statistics on one synthetic data set whose answers are known."""

from __future__ import annotations

import dataclasses

from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import sparse, stats

from meg_tokens.analysis import (
    commitment_timing as ct,
    evidence_regressors as ev,
    individual_diffs as ind,
    lateralization as lat,
    pretrial_history as pt,
    state_space_regional as reg,
    state_space_stats as ss,
    token_kernels as tk,
    trials as tr_mod,
)
from meg_tokens.behavior.features import design_spd_at_decision
from meg_tokens.behavior.math.inference import ols_slope_summary, t_confidence_interval
from meg_tokens.behavior.math.probability import decisive_token_index
from meg_tokens.behavior.math.regression import firth_logistic
from meg_tokens.cli.main import build_parser
from meg_tokens.core import StateSpaceAnalysisConfig, constants as C
from meg_tokens.meg.band_power import decimate_complete
from meg_tokens.reports import state_space as ss_plot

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


def analysis_tables(rl_shift: float = 0.0, *, late_choice: bool = False) -> dict[str, Any]:
    """Tables and HDF5 payloads for PC1 ("choice"), PC2 ("urgency") and PC3 ("evidence")."""
    recs = records(rl_shift)
    tr, projs = recs[0]["enter_trials"], _synthetic_lock_projections(recs)
    ent, dec = projs["enter"], projs["decision"]
    c12 = {k.removeprefix("class12_"): ent[k] for k in ent if k.startswith("class12_")}
    c12["times"] = TIMES["enter"]
    urg = ss.evaluate_urgency_gate(CELL, {"beta": c12}, single_lock(recs, "enter"), REPLICATED)
    choice = ss.evaluate_choice_gate_terms({"beta": ent}, REPLICATED)
    pre_ch = ss.evaluate_choice_pre_movement_terms({"beta": ent}, {"beta": dec}, REPLICATED, choice)
    if late_choice:
        pre_ch.loc[pre_ch["lock"].eq("decision"), "choice_rl_pass"] = False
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
    naming = ss.build_naming_criteria(
        CELL, rep, anat, parcel, urg, choice, align, ev_slopes, signs, pre_ch
    )
    trials = ss.trial_scores(recs, {"beta": [2]}, signs, choice_components={"beta": [1]})
    urg_tr, ch_tr = trials.loc[trials["urgency"]], trials.loc[trials["choice"]]
    commit_reg, slopes = ss.compute_commitment_dt_regression(CELL, urg_tr)
    ch_reg, ch_slopes = ss.compute_commitment_dt_regression(CELL, ch_tr, toward_chosen=True)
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
    assert ss_plot.component_label(naming, "beta", 1)[0] == 'β PC1 "choice"'
    late = analysis_tables(rl_shift, late_choice=True)["components/naming_criteria"]
    assert ss_plot.component_label(late, "beta", 1)[0] == 'β PC1 "movement"'
    changed = naming.compare(late)
    assert list(changed.columns.get_level_values(0).unique()) == ["assigned_quoted_label"]
    both = naming.assign(component=naming["component"].replace(3, 1))
    assert ss_plot.component_label(both, "beta", 1)[0] == 'β PC1 "choice/evidence"'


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
    motor = {roi: np.array([0]) for roi in C.MOTOR_BETA_ROIS}
    level_r, level_p = lat.level_tables(lat_r, {"decision": t_r}, motor, ["4"])
    exp_level = ramp.mean(axis=1)
    exp_p = stats.ttest_1samp(exp_level, 0.0).pvalue
    assert level_r["mean_diff_db"].tolist() == pytest.approx([exp_level.mean()] * 2)
    assert level_p[["mean_diff_db", "q_fdr"]].iloc[0].tolist() == pytest.approx(
        [exp_level.mean(), exp_p]
    )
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
        }
    g_b = {
        "subjects": subs,
        "groups": list(C.FIT_GROUP_QUERIES),
        "times": t,
        "speed_times": st,
        "condition_metrics": {k: cm for k in ("top4", "pc1", "pc2", "pc3")},
        "pair_metrics": {k: pm for k in ("top4", "pc1", "pc2", "pc3")},
    }
    g0 = ss.compute_geometry_stats({"beta": g_b}, REPLICATED, motor_ms, naming, n_permutations=40)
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
    rows, sub_a, cond_a = [], [], []
    for i, sub in enumerate(subs):
        diff_s = 0.40 + 0.80 * (0.5 if i < 3 else -0.5)
        for c_i, cond in enumerate(C.TASK_CONDITIONS):
            for r_i in range(2):
                val = (diff_s if c_i == 0 else 0.0) + (0.04 if r_i == 0 else -0.04)
                rows.append(np.full((1, 4), 10.0**val))
                sub_a.append(sub)
                cond_a.append(cond)
    rb = {
        "b_run_linear": np.stack(rows),
        "subject": np.array(sub_a),
        "condition": np.array(cond_a),
        "bands": np.array(["beta"]),
        "sources": np.array(srcs),
    }
    comp = {"beta": np.array([[0.5, 0.5, 0.5, 0.5]])}
    t_in = (rb, comp, {"beta": srcs}, {"beta": [1]}, {("beta", 1): -1.0}, first, adj)
    out.update({f"tonic/{k}": v for k, v in reg.tonic_baseline_tables(*t_in).items()})
    t_fb, t_dt = np.round(np.linspace(-0.5, 1.5, 21), 4), np.round(np.linspace(-1.0, 0.0, 11), 4)
    n_cluster = int(((t_fb >= 0.0) & (t_fb <= 1.0)).sum())
    n_rf, n_re = len(reg.rois_360(srcs, frontal_theta=True)), len(reg.rois_360(srcs))

    def planted(level: float, n_times: int, n_roi_times: int, n_rois: int) -> dict[str, Any]:
        """Participant effects at ``level`` plus 0.1 per participant index."""
        spread = level + 0.1 * S
        return {
            "regions": np.broadcast_to(spread[:, None, None], (N_SUB, n_times, 4)),
            "rois": np.broadcast_to(spread[:, None, None], (N_SUB, n_roi_times, n_rois)),
            "region_window": np.broadcast_to(spread[:, None], (N_SUB, 4)),
            "roi_window": np.broadcast_to(spread[:, None], (N_SUB, n_rois)),
        }

    b_fb = {
        "error_minus_correct": planted(1.5, n_cluster, t_fb.size, n_rf),
        "beta_spd": planted(0.8, n_cluster, t_fb.size, n_rf),
        "pc_scores": np.stack([np.ones((N_SUB, t_fb.size, 3)), np.zeros((N_SUB, t_fb.size, 3))], 1),
    }
    fb_s = {
        k: np.full((N_SUB, 4), 0.1) + 0.02 * S[:, None] for k in ("error_minus_correct", "beta_spd")
    }
    signs = {("beta", c): 1.0 for c in (1, 2, 3)}
    fb_t = reg.feedback_tables({"beta": b_fb}, fb_s, t_fb, srcs, REPLICATED, signs, adj, "dss")
    out.update({f"feedback/{k}": v for k, v in fb_t.items()})
    effect = partial(
        reg.regional_effect_tables,
        sources=srcs,
        rois=list(reg.rois_360(srcs)),
        adj_360=adj,
        n_jobs=1,
    )
    dt_t = effect(
        {"beta": planted(1.2, t_dt.size, t_dt.size, n_re)},
        t_dt,
        t_dt,
        C.LEVEL_WINDOW_S,
        {},
        "mean_beta_logdt",
        seed_seq=np.random.SeedSequence(C.PREPRESS_DT_SEED),
    )
    out.update({f"prepress_dt/regional_logdt_{k}": v for k, v in dt_t.items()})
    dec_t = effect(
        {"beta": planted(2.0, t_dt.size, t_dt.size, n_re)},
        t_dt,
        t_dt,
        C.DECISIVE_TOKEN_SCALAR_WINDOW_S,
        {"contrast": "error_minus_correct"},
        "mean_diff_db",
        seed_seq=np.random.SeedSequence(C.DECISIVE_TOKEN_SEED),
    )
    out.update({f"prepress_dt/decisive_token_slow_errors_{k}": v for k, v in dec_t.items()})
    return out


def _kernels_and_timing_fixture_tables(subs: list[str]) -> dict[str, Any]:
    srcs = ["L_4_ROI-lh", "L_FOP4_ROI-lh", "R_4_ROI-rh", "R_FOP4_ROI-rh"]
    stems = ["4", "FOP4"]
    adj4 = sparse.eye(4, format="csr")
    adj2 = sparse.eye(2, format="csr")
    lags = np.round(np.linspace(-0.10, 0.60, 15), 6)
    n_lag = lags.size
    lh_drop = 1.5 + 0.05 * S[:, None, None]
    b_pre = np.zeros((N_SUB, n_lag, 4))
    b_post = np.zeros((N_SUB, n_lag, 4))
    b_slow = np.zeros((N_SUB, n_lag, 4))
    b_pre[:, :, :2] = 0.5 + lh_drop
    b_post[:, :, :2] = 0.5
    b_slow[:, :, :2] = 0.2 + 0.02 * S[:, None, None]
    tk_band = {
        "betas": {
            "pre": b_pre,
            "pre_slow": b_pre,
            "post": b_post,
            "post_premove": b_post,
            "after_press_slow": b_slow,
        },
        "betas_without_eye": {
            "pre": 0.5 * b_pre,
            "pre_slow": b_pre,
            "post": b_post,
            "post_premove": b_post,
            "after_press_slow": b_slow,
        },
        "n_events": {p: np.full(N_SUB, 40, dtype=int) for p in C.TOKEN_KERNEL_PERIODS},
        "n_correction_excluded": {p: np.zeros(N_SUB, dtype=int) for p in C.TOKEN_KERNEL_PERIODS},
        "n_epoch_excluded": np.zeros(N_SUB, dtype=int),
    }
    sent_b = {
        p: np.full((N_SUB, n_lag, 4), 0.1) + 0.01 * S[:, None, None] for p in C.TOKEN_KERNEL_PERIODS
    }
    sent_res = {**tk_band, "betas": sent_b}
    pc_b = {
        "pre": np.full((N_SUB, n_lag, 3), 2.0) + 0.05 * S[:, None, None],
        "post": np.full((N_SUB, n_lag, 3), 0.5),
        "post_premove": np.full((N_SUB, n_lag, 3), 0.5),
        "after_press_slow": np.full((N_SUB, n_lag, 3), 0.1),
        "pre_slow": np.full((N_SUB, n_lag, 3), 1.0) + 0.05 * S[:, None, None],
    }
    pc_lead = {
        "pre": np.full((N_SUB, n_lag, 3), 0.4) + 0.02 * S[:, None, None],
        "pre_slow": np.full((N_SUB, n_lag, 3), 0.4),
        "post": np.full((N_SUB, n_lag, 3), 0.1),
        "post_premove": np.full((N_SUB, n_lag, 3), 0.1),
        "after_press_slow": np.full((N_SUB, n_lag, 3), 0.05),
    }
    pc_res = {**tk_band, "betas": pc_b, "lead_betas": pc_lead}
    signs = {("beta", c): 1.0 for c in (1, 2, 3)}
    tk_inputs = tk.KernelInputs(
        subjects=subs,
        sources=srcs,
        stems=stems,
        adj_360=adj4,
        adj_180=adj2,
        stream="dss",
        replicated=REPLICATED,
        display_signs=signs,
        n_permutations=80,
    )
    tk_tbls = tk.token_kernel_tables(
        {"beta": tk_band}, sent_res, lags, tk_inputs, pc_by_band={"beta": pc_res}
    )
    cr_t = np.round(np.arange(-0.60, 0.301, 0.01), 6)
    cr_curve = np.where(cr_t < 0.0, -0.5, 0.8)
    cr_subs = [
        {
            "times": cr_t,
            "curves": {"beta": np.tile((cr_curve + 0.02 * s)[:, None], (1, 3))},
            "n_trials": {"beta": 20},
        }
        for s in S
    ]
    cr_tbls = ss.crossing_test_tables(cr_subs, cr_t, REPLICATED, signs, n_permutations=80)
    t_ct = np.round(np.arange(-1.20, 0.801, 0.01), 6)
    dm_r = np.array([-0.03, -0.02, -0.01, 0.0, 0.0, 0.01, 0.02, 0.03])
    dm_l = np.array([-0.02, -0.03, 0.0, -0.01, 0.01, 0.0, 0.03, 0.02])
    bases = np.column_stack([0.44 + dm_r, 0.44 + dm_l])
    # Parcel 0 ("4"): commitment-locked (enter slope -1, decision slope 0).
    # Parcel 1 ("FOP4"): press-locked (enter slope 0, decision slope +1).
    reg_en = np.zeros((N_SUB, 2, t_ct.size, 4), dtype=float)
    reg_dec = np.zeros((N_SUB, 2, t_ct.size, 4), dtype=float)
    for h_i in range(2):
        dm = bases[:, h_i] - bases[:, h_i].mean()
        c_en = np.exp(-(((t_ct[None, :] + dm[:, None] + 0.25) / 0.12) ** 2))
        c_dec = np.exp(-(((t_ct[None, :] + 0.25) / 0.12) ** 2))
        p_en = np.exp(-(((t_ct[None, :] + 0.10) / 0.12) ** 2))
        p_dec = np.exp(-(((t_ct[None, :] - dm[:, None] + 0.10) / 0.12) ** 2))
        reg_en[:, h_i, :, 0] = c_en
        reg_en[:, h_i, :, 1] = p_en
        reg_dec[:, h_i, :, 0] = c_dec
        reg_dec[:, h_i, :, 1] = p_dec
    pair_en = reg_en[:, :, :, :2].copy()
    pair_dec = reg_dec[:, :, :, :2].copy()
    pc_en = np.stack([reg_en[:, :, :, 0], reg_en[:, :, :, 1], reg_en[:, :, :, 0]], axis=-1)
    pc_dec = np.stack([reg_dec[:, :, :, 0], reg_dec[:, :, :, 1], reg_dec[:, :, :, 0]], axis=-1)
    ct_inputs = ct.TimingInputs(
        subjects=subs,
        sources=srcs,
        stems=stems,
        adj_360=adj4,
        adj_180=adj2,
        replicated=REPLICATED,
        display_signs=signs,
        n_permutations=80,
        min_valid=6,
    )
    ct_tbls = ct.commitment_timing_tables(
        {
            ("beta", "enter"): {"region_360": reg_en, "pair_180": pair_en},
            ("beta", "decision"): {"region_360": reg_dec, "pair_180": pair_dec},
        },
        {"enter": t_ct, "decision": t_ct},
        bases,
        ct_inputs,
        pc_curves={("beta", "enter"): pc_en, ("beta", "decision"): pc_dec},
    )
    return {
        **{f"token_kernels/{k}": v for k, v in tk_tbls.items()},
        **{f"token_kernels/{k}": v for k, v in cr_tbls.items()},
        **{f"commitment_timing/{k}": v for k, v in ct_tbls.items()},
    }


def _synthetic_individual_diffs_inputs(
    subs: list[str], *, perturb_last: float = 0.0, boundary_hit_first: bool = False
) -> tuple[Any, ...]:
    """Shared synthetic behavioural profiles, SSM fits, projections, baselines, and kernel drops."""
    srcs, stems = SOURCES["beta"], ["4", "V1"]
    dt_ms = np.linspace(500.0, 1200.0, N_SUB)
    sat_ms = np.array([100.0, 150.0, 120.0, 200.0, 180.0, 250.0, 220.0, 300.0])
    prof_beh = pd.DataFrame({"subject": subs, "mean_dt_ms": dt_ms, "sat_adjustment_ms": sat_ms})
    ssm_orig = {
        sub: pd.DataFrame(
            {
                "model": ["urgency", "urgency"],
                "condition": ["fast", "slow"],
                "converged": [True, True],
                "urgency_scale": [0.5 + 0.1 * i, 1.0 + 0.2 * i],
                "boundary_parameters": ["", ""],
            }
        )
        for i, sub in enumerate(subs)
    }
    ssm_exp = {
        sub: df.assign(
            configuration=C.INDIVIDUAL_DIFFS_EXPANDED_CONFIG,
            urgency_scale=df["urgency_scale"] + 0.15,
            boundary_parameters=["urgency_scale" if (boundary_hit_first and i == 0) else "", ""],
        )
        for i, (sub, df) in enumerate(ssm_orig.items())
    }
    t_dec = np.linspace(-0.5, 0.0, 6)
    u_true = 2.0 + 0.005 * dt_ms
    u_true[-1] += perturb_last
    s_true = 1.0 + 0.01 * sat_ms
    fit_scores = np.zeros((N_SUB, 4, t_dec.size, 3), dtype=float)
    alpha_scores = np.zeros((N_SUB, 4, t_dec.size, 3), dtype=float)
    for i in range(N_SUB):
        fit_scores[i, :, :, 1] = u_true[i] * t_dec[None, :]
        fit_scores[i, [0, 2], :, 0] = 0.5 * s_true[i]
        fit_scores[i, [1, 3], :, 0] = -0.5 * s_true[i]
        alpha_sep = 50.0 + 0.05 * dt_ms[i]
        alpha_scores[i, [0, 2], :, 2] = 0.5 * alpha_sep
        alpha_scores[i, [1, 3], :, 2] = -0.5 * alpha_sep
    projs = {
        "beta": {"times": t_dec, "fit_names": list(C.FIT_GROUP_QUERIES), "fit_scores": fit_scores},
        "alpha": {
            "times": t_dec,
            "fit_names": list(C.FIT_GROUP_QUERIES),
            "fit_scores": alpha_scores,
        },
    }
    naming = pd.DataFrame(
        [
            ("beta", 2, "primary", "urgency", 1.0),
            ("beta", 1, "primary", "choice", 1.0),
            ("alpha", 3, "primary", "choice", 1.0),
        ],
        columns=["band", "component", "gate_status", "candidate_label", "display_sign"],
    )
    t_true, k_true = 0.2 + 0.001 * dt_ms, 0.5 + 0.003 * dt_ms
    fast_b = np.stack([np.full((1, 4), 1.0 + t_true[i]) for i in range(N_SUB)])
    slow_b = np.full((N_SUB, 1, 4), 1.0)
    run_base = {
        "b_run_linear": np.power(10.0, np.concatenate([fast_b, slow_b])),
        "subject": subs + subs,
        "condition": [C.FAST_CONDITION] * N_SUB + [C.SLOW_CONDITION] * N_SUB,
        "bands": ["beta"],
        "sources": srcs,
    }
    k_rows = [(subs[i], "beta", "roi_pair", "M1_S1", k_true[i]) for i in range(N_SUB)] + [
        (subs[i], "beta", "pair_180", st, k_true[i]) for i in range(N_SUB) for st in stems
    ]
    k_df = pd.DataFrame(k_rows, columns=["subject", "band", "representation", "target", "value"])
    inputs = ind.IndividualDiffsInputs(
        subjects=subs,
        sources=srcs,
        stems=stems,
        adj_360=sparse.eye(4, format="csr"),
        adj_180=sparse.eye(2, format="csr"),
        measure="db_run",
        n_permutations=40,
    )
    return dt_ms, u_true, prof_beh, ssm_orig, ssm_exp, naming, projs, run_base, k_df, inputs


def _pretrial_and_individual_diffs_fixture_tables(subs: list[str]) -> dict[str, Any]:
    """Planted pretrial history and individual-difference tables for figure and group tests."""
    srcs, stems = SOURCES["beta"], ["4", "V1"]
    adj4, adj2 = sparse.eye(4, format="csr"), sparse.eye(2, format="csr")
    w_prim = C.PRETRIAL_PRIMARY_WINDOW_S
    pt_subs = [
        {
            "windows": {
                w_prim: {
                    "post_error_360": np.array([1.2, -0.4, 1.2, -0.4]) + 0.05 * s,
                    "error_neighbors_360": np.array([0.8, -0.2, 0.8, -0.2]) + 0.04 * s,
                    "prev_hand_180": np.array([0.9, -0.3]) + 0.03 * s,
                    "post_error_pc": np.array([1.0, -0.5, 0.2]) + 0.05 * s,
                    "error_neighbors_pc": np.array([0.6, -0.3, 0.1]) + 0.03 * s,
                }
            },
            "choice": {
                w_prim: {
                    "all": {"beta": 0.4 + 0.02 * s, "converged": True, "n_trials": 400},
                    "ambiguous": {"beta": 0.5 + 0.03 * s, "converged": True, "n_trials": 100},
                }
            },
        }
        for s in S
    ]
    pt_sents = [
        {
            "effects": {
                (w_prim, c): np.linspace(0.1, 0.5, len(C.PRETRIAL_SENTINEL_NAMES)) + 0.01 * s
                for c in ("post_error", "error_neighbors", "prev_hand")
            },
            "counts": {
                "n_linked": 400,
                "n_post_error": 70,
                "n_post_correct": 330,
                "local_candidates": 68,
                "local_run_start": 1,
                "local_e2_error": 10,
                "local_e2_invalid": 0,
                "local_retained": 57,
                "local_meg_usable": 55,
            },
        }
        for s in S
    ]
    pt_in = pt.PretrialInputs(
        sources=srcs,
        stems=stems,
        adj_360=adj4,
        adj_180=adj2,
        windows=(w_prim,),
        replicated=REPLICATED,
        display_signs={("beta", c): 1.0 for c in (1, 2, 3)},
        n_permutations=40,
    )
    pt_tbls = pt.pretrial_history_tables({"beta": pt_subs}, pt_sents, pt_in)
    _, _, prof_beh, ssm_orig, ssm_exp, naming, projs, run_base, k_df, ind_in = (
        _synthetic_individual_diffs_inputs(subs)
    )
    ind_tbls = ind.individual_diffs_tables(
        prof_beh, ssm_orig, ssm_exp, naming, projs, run_base, k_df, ["beta"], ind_in
    )
    return {
        **{f"post_error_pretrial/{k}": v for k, v in pt_tbls.items()},
        **{f"individual_diffs/{k}": v for k, v in ind_tbls.items()},
    }


def regional_tables() -> dict[str, Any]:
    """Planted geometry, tonic, feedback, pre-press, decisive, kernel, and timing tables."""
    subs = [f"H{s + 1:02d}" for s in S]
    return {
        **_geometry_fixture_tables(subs),
        **_regional_power_fixture_tables(subs),
        **_kernels_and_timing_fixture_tables(subs),
        **_pretrial_and_individual_diffs_fixture_tables(subs),
    }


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
    r_op = tbls["tonic/rois"].query("roi_group == 'operculum_control'").iloc[0]
    assert r_op["mean_diff_log10"] == pytest.approx(0.30, abs=1e-9)
    assert r_op["order_adj_mean"] == pytest.approx(0.40, abs=1e-9)
    pc = tbls["tonic/pcs"].query("component == 1").iloc[0]
    assert pc["order_adj_mean"] == pytest.approx(-8.0, abs=1e-6)
    assert decisive_token_index([1] * 8 + [2] * 7) == 8


def test_feedback_prepress_and_decisive_designs_exact():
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
    assert np.nanmean(fb["error_minus_correct"]["regions"]) == pytest.approx(
        1.5 + 0.8 * spd[is_err == 1].mean(), abs=0.15
    )
    assert np.nanmean(fb["beta_spd"]["regions"]) == pytest.approx(0.8, abs=1e-4)
    t_en = np.round(np.linspace(-1.0, 1.0, 201), 4)
    y_dt = 1.2 * np.log(tr["dt_ms"].to_numpy(float) / 1e3) + 0.5 * tr["condition"].eq("Fast")
    p_en = np.broadcast_to(y_dt.to_numpy()[:, None, None], (len(tr), 4, t_en.size))
    dt_band = reg.subject_prepress_dt_band(p_en, t_en, tr.query(C.SLOPE_TRIAL_QUERY), rois_en)
    assert dt_band["regions"] == pytest.approx(1.2, abs=1e-4)
    tt = [[200.0 * k for k in range(1, 16)] for _ in range(len(tr))]
    sbeh = {
        (C.SLOW_CONDITION, 1): pd.DataFrame(
            {"nTrialIndex": tr["nTrialIndex"], "tTime": tt, "tEnterTarget": 1200.0}
        )
    }
    s_en = {k: np.zeros((len(tr), t_en.size)) for k in C.SENTINEL_NAMES}
    dprep = reg.subject_decisive_prep(tr, t_en, s_en, sbeh)
    assert dprep["counts"]["usable"] and dprep["counts"]["settled_excluded"] == 0
    p_d = np.broadcast_to((2.0 * is_err)[:, None, None], (len(tr), 4, t_en.size))
    db = reg.subject_decisive_band(p_d, dprep, rois_en)
    assert np.nanmean(db["region_window"]) == pytest.approx(2.0, abs=1e-4)


def test_commit_scalars_and_spd_at_shift_exact():
    dirs_15 = "111111112222222"
    logged_tt = [200.0 * k + 14.0 for k in range(1, 16)]
    sp_2 = design_spd_at_decision(dirs_15, target=1, n_tokens_at_decision=2)
    sp_3 = design_spd_at_decision(dirs_15, target=1, n_tokens_at_decision=3)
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


def test_evidence_slopes_and_pre_movement_choice_exact():
    rng = np.random.default_rng(7)
    n_tr, n_t = 40, 4
    tr = pd.DataFrame(
        {
            "condition": ["Fast"] * 20 + ["Slow"] * 20,
            "trial_class_name": ["easy"] * 18 + ["misleading"] * 2 + ["easy"] * 20,
            "choice_side": ([1, 2] * 9) + [1, 1] + ([1, 2] * 10),
        }
    )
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
    windows = set(zip(pre_ch["window_start_s"], pre_ch["window_end_s"], strict=True))
    assert windows == {(-0.5, -0.15), (-0.5, 0.0)}
    pc1 = pre_ch.query("component == 1")
    assert pc1["main_choice_rl_pass"].all() and pc1["choice_rl_pass"].all()
    assert pc1["main_choice_err_ch_pass"].all() and pc1["choice_err_ch_pass"].all()


def test_token_kernel_press_correction_and_eye_fixture_exact():
    # Exact press-correction fixture: 4 trials per speed x hand, Right +++-, Left +--- (r=0.5),
    # fixed token latency -0.70 s, planted K(tau) = 2 + tau, H_R(q) = 5 + 3q, H_L(q) = -4 + q^2.
    q = np.round(np.arange(-1.5, 2.001, 0.01), 6)
    lags = np.round(np.arange(-0.10, 0.601, 0.01), 6)
    planted_k = 2.0 + lags
    rows = []
    tt_list = []
    dirs_list = []
    e_tok = -0.70
    t_enter = 2000.0
    # Token 0 at -0.70 s; the other 14 follow the press 170 ms apart (the Slow spacing), outside
    # token 0's window and with at most three following tokens per window.
    t_times = [t_enter + 1000.0 * e_tok] + [t_enter + 170.0 * k for k in range(1, 15)]
    idx = 1
    for cond in C.TASK_CONDITIONS:
        for side, d0_seq in ((1, (1, 1, 1, 2)), (2, (1, 2, 2, 2))):
            for d0 in d0_seq:
                rows.append(
                    {
                        "condition": cond,
                        "run": 1,
                        "nTrialIndex": idx,
                        "choice_side": side,
                        "primary_analysis_eligible": True,
                        "design_time_alignment_valid": True,
                        "token_log_short": False,
                        "motor_baseline_ms": 400.0,
                        "token_directions": str(d0) + "1" * 14,
                    }
                )
                tt_list.append(t_times)
                dirs_list.append(1.0 if d0 == 1 else -1.0)
                idx += 1
    trials = pd.DataFrame(rows)
    beh = {
        (cond, 1): pd.DataFrame(
            {
                "nTrialIndex": trials.loc[trials["condition"].eq(cond), "nTrialIndex"],
                "tTime": [t_times] * 8,
                "tEnterTarget": t_enter,
            }
        )
        for cond in C.TASK_CONDITIONS
    }
    events = tk.prepare_token_events(trials, beh, q, shift_s=0.0)
    pre_idx = np.flatnonzero(events["periods"]["pre"])
    assert pre_idx.size == 16
    # Build press-locked curves with H_R(q), H_L(q), speed offset, and planted token kernel K(tau).
    power = np.zeros((16, q.size, 2), dtype=float)
    win_idx = np.rint((e_tok + lags - q[0]) / 0.01).astype(int)
    for i in range(16):
        h_curve = 5.0 + 3.0 * q if trials.loc[i, "choice_side"] == 1 else -4.0 + q**2
        sp_off = 1.2 if trials.loc[i, "condition"] == C.FAST_CONDITION else -0.8
        power[i, :, 0] = h_curve + sp_off
        power[i, win_idx, 0] += dirs_list[i] * planted_k
        power[i, :, 1] = power[i, :, 0]
    orig_copy = power.copy()

    # Zero eye traces: constant eye columns dropped; recover K(tau) = 2 + tau, less its
    # mean before the token, to 1e-10.
    zero_sent = {name: np.zeros((16, q.size), dtype=float) for name in C.SENTINEL_NAMES}
    res_zero = tk.subject_token_kernels(
        power, trials, events, eye_covariates=tk.prepare_eye_covariates(zero_sent, trials, events)
    )
    exp_k = planted_k - planted_k[lags <= 1e-9].mean()  # relative to the slope before the token
    np.testing.assert_allclose(res_zero["betas"]["pre"][:, 0], exp_k, atol=1e-10)
    np.testing.assert_array_equal(power, orig_copy)

    # Non-zero eye traces independent of focal direction: leave K(tau) unchanged (with or without
    # an added eye confound). Within each 4-trial cell, weights sum to 0 on identical-dir trials.
    heog_w = np.tile([1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1.0], 2)
    veog_w = np.tile([1.0, -0.5, -0.5, 0.0, 0.0, 1.0, -0.5, -0.5], 2)
    heog = np.outer(heog_w, np.cos(2.0 * np.pi * q))
    veog = np.outer(veog_w, np.sin(2.0 * np.pi * q))
    sent_nz = {
        "veog": veog,
        "heog": heog,
        "rim_65_100": zero_sent["veog"],
        "rim_110_140": zero_sent["veog"],
    }
    eye_cov = tk.prepare_eye_covariates(sent_nz, trials, events)
    res_indep = tk.subject_token_kernels(power, trials, events, eye_covariates=eye_cov)
    np.testing.assert_allclose(res_indep["betas"]["pre"][:, 0], exp_k, atol=1e-10)
    power_eye = power.copy()
    power_eye[:, :, 0] += 3.0 * heog + 1.5 * veog
    res_eye = tk.subject_token_kernels(power_eye, trials, events, eye_covariates=eye_cov)
    np.testing.assert_allclose(res_eye["betas"]["pre"][:, 0], exp_k, atol=1e-10)

    # Original curves preserved for timing.
    c2_curves = ct.participant_timing_curves(np.swapaxes(power, 1, 2), trials)
    assert np.isclose(c2_curves["region_360"][0, 0, 0], 5.0 + 3.0 * q[0] + 0.2, atol=1e-5)


def test_token_kernels_and_commitment_timing_tables_exact():
    tbls = regional_tables()
    exp_drop = float((1.5 + 0.05 * S).mean())
    curves, without = (
        tbls[f"token_kernels/{name}"]
        .query("representation == 'roi_pair' and target == 'M1_S1' and lag_s == 0.0")
        .set_index("period")["mean_beta"]
        for name in ("regional_kernels_summary", "planned_roi_without_eye")
    )
    assert curves["pre_minus_post_premove"] == pytest.approx(exp_drop, abs=1e-9)
    assert curves["pre"] - curves["post_premove"] == pytest.approx(exp_drop, abs=1e-9)
    assert without["pre"] == pytest.approx(0.5 * curves["pre"], abs=1e-9)
    clusters, change = (
        tbls[f"token_kernels/planned_roi_{name}"].query("target == 'M1_S1'").set_index("contrast")
        for name in ("clusters", "eye_change_clusters")
    )
    assert clusters.loc["pre", "mean_beta"] == pytest.approx(curves["pre"], abs=1e-9)
    assert change.loc["pre", "mean_beta"] == pytest.approx(0.5 * curves["pre"], abs=1e-9)
    assert change.loc["after_press_slow", "cluster_idx"] == 0
    p_drop = tbls["token_kernels/participant_kernel_drop"].query(
        "representation == 'roi_pair' and target == 'M1_S1'"
    )
    assert set(p_drop.columns) == {
        "subject",
        "band",
        "representation",
        "target",
        "value",
        "n_pre",
        "n_post",
        "window_start_s",
        "window_end_s",
    }
    assert p_drop["value"].to_numpy() == pytest.approx(1.5 + 0.05 * S, abs=1e-9)
    sent_row = (
        tbls["token_kernels/sentinel_kernels"]
        .query("sentinel == 'veog' and period == 'pre' and lag_s == 0.0")
        .iloc[0]
    )
    sent_pre = 0.1 + 0.01 * S
    assert sent_row["mean_beta"] == pytest.approx(float(sent_pre.mean()), abs=1e-9)
    assert sent_row[["ci95_low", "ci95_high"]].tolist() == pytest.approx(
        t_confidence_interval(sent_pre), abs=1e-9
    )
    pc_pre = 2.0 + 0.05 * S
    exp_pc_mass = 15.0 * float(pc_pre.mean() / (pc_pre.std(ddof=1) / np.sqrt(N_SUB)))
    pc_cl = (
        tbls["token_kernels/pc_kernels_clusters"]
        .query("band == 'beta' and component == 1 and contrast == 'pre'")
        .iloc[0]
    )
    assert pc_cl["cluster_mass"] == pytest.approx(exp_pc_mass, abs=1e-9)
    pc_sum_comps = set(
        tbls["token_kernels/regional_kernels_summary"]
        .query("representation == 'pc'")["component"]
        .dropna()
        .astype(int)
    )
    assert pc_sum_comps == {1, 2, 3}

    # Event design: Fast-burst net sum, exact shift reassignment, and >3 following-token cap.
    q = np.round(np.arange(-1.5, 2.001, 0.01), 6)
    tr_ev = pd.DataFrame(
        {
            "condition": [C.FAST_CONDITION, C.SLOW_CONDITION],
            "run": [1, 1],
            "nTrialIndex": [1, 1],
            "choice_side": [1, 1],
            "primary_analysis_eligible": [True, True],
            "design_time_alignment_valid": [True, True],
            "token_log_short": [False, False],
            "motor_baseline_ms": [400.0, 400.0],
            "token_directions": ["111111111111111", "111111111111111"],
        }
    )
    t_fast = [1000.0 + 200.0 * k for k in range(6)] + [2020.0 + 20.0 * k for k in range(9)]
    t_slow = [1000.0 + 200.0 * k for k in range(6)] + [2170.0 + 170.0 * k for k in range(9)]
    beh_ev = {
        (C.FAST_CONDITION, 1): pd.DataFrame(
            {"nTrialIndex": [1], "tTime": [t_fast], "tEnterTarget": [2000.0]}
        ),
        (C.SLOW_CONDITION, 1): pd.DataFrame(
            {"nTrialIndex": [1], "tTime": [t_slow], "tEnterTarget": [2000.0]}
        ),
    }
    ev0 = tk.prepare_token_events(tr_ev, beh_ev, q, shift_s=0.0)
    ev1 = tk.prepare_token_events(tr_ev, beh_ev, q, shift_s=0.1)
    assert ev0["design"][:, -1].max() == 9.0
    assert int(ev0["periods"]["pre"].sum()) == 6
    assert int(ev1["periods"]["pre"].sum()) == 8
    t_bad = [1500.0 + 100.0 * k for k in range(15)]
    beh_bad = {
        (C.SLOW_CONDITION, 1): pd.DataFrame(
            {"nTrialIndex": [1], "tTime": [t_bad], "tEnterTarget": [3500.0]}
        )
    }
    with pytest.raises(ValueError, match="cap"):
        tk.prepare_token_events(tr_ev.iloc[[1]], beh_bad, q)

    # Exact statsmodels OLS slope summary with orthogonal residual.
    x_ols = np.array([0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    x0 = x_ols - x_ols.mean()
    raw_e = np.array([1.0, -1.0, 0.5, -0.5, -1.0, 1.0])
    resid = raw_e - raw_e.mean() - (np.dot(raw_e, x0) / np.dot(x0, x0)) * x0
    resid = 0.02 * resid / np.linalg.norm(resid)
    y_ols = 0.5 - 1.0 * x_ols + resid
    s0 = ols_slope_summary(x_ols, y_ols, null_slope=0.0)
    sm1 = ols_slope_summary(x_ols, y_ols, null_slope=-1.0)
    exp_t = float(-np.sqrt(4.0 * np.dot(x0, x0) / np.dot(resid, resid)))
    assert s0["n_subjects"] == 6
    assert s0["slope"] == pytest.approx(-1.0, abs=1e-12)
    assert s0["intercept"] == pytest.approx(0.5, abs=1e-12)
    assert s0["t"] == pytest.approx(exp_t, abs=1e-9)
    assert s0["p"] == pytest.approx(float(2.0 * stats.t.sf(abs(exp_t), 4)), abs=1e-12)
    assert sm1["t"] == pytest.approx(0.0, abs=1e-12)
    assert sm1["p"] == pytest.approx(1.0, abs=1e-12)
    short = ols_slope_summary(np.array([1.0, 2.0]), np.array([1.0, 2.0]))
    assert short["n_subjects"] == 2
    assert np.isnan(short["slope"])

    # Exact planted enter (-1 / 0) and decision (0 / +1) slopes, descriptive checks & reliability.
    ct_reg = tbls["commitment_timing/lag_regression_regional"]
    m1_en0 = ct_reg.query(
        "representation == 'roi_pair' and target == 'M1_S1' and lock == 'enter' "
        "and hand == 'right' and null_slope == 0.0"
    ).iloc[0]
    m1_dec = ct_reg.query(
        "representation == 'roi_pair' and target == 'M1_S1' and lock == 'decision' "
        "and hand == 'right' and null_slope == 0.0"
    ).iloc[0]
    fop_dec = ct_reg.query(
        "representation == 'roi_pair' and target == 'operculum_control' and lock == 'decision' "
        "and hand == 'right' and null_slope == 1.0"
    ).iloc[0]
    m1_rl = ct_reg.query(
        "representation == 'roi_pair' and target == 'M1_S1' and lock == 'enter' "
        "and hand == 'right_minus_left'"
    ).iloc[0]
    assert m1_en0["slope"] == pytest.approx(-1.0, abs=1e-9)
    assert m1_en0["mean_baseline_s"] == pytest.approx(0.44, abs=1e-9)
    assert m1_en0["mean_lag_s"] == pytest.approx(0.0, abs=1e-9)
    assert m1_dec["slope"] == pytest.approx(0.0, abs=1e-9)
    assert np.isnan(m1_dec["q_fdr"])
    assert fop_dec["slope"] == pytest.approx(1.0, abs=1e-9)
    assert np.isnan(fop_dec["q_fdr"])
    assert np.isnan(m1_rl["q_fdr"])
    assert m1_rl["n_valid"] == N_SUB
    part_lags = tbls["commitment_timing/participant_lags"]
    pc_lag_comps = set(part_lags.query("representation == 'pc'")["component"].dropna().astype(int))
    assert pc_lag_comps == {1, 2, 3}
    assert {"median_peak_correlation", "n_valid", "n_edge", "n_tied", "reliable"} <= set(
        ct_reg.columns
    )
    # Default min_valid=24 marks N=8 targets unreliable with NaN slope/p; shift-0 lookup applies.
    t_ct = np.round(np.arange(-1.20, 0.801, 0.01), 6)
    flat_c = np.zeros((N_SUB, 2, t_ct.size, 4))
    dp4_inputs = ct.TimingInputs(
        subjects=[f"H{s + 1:02d}" for s in S],
        sources=["L_4_ROI-lh", "L_FOP4_ROI-lh", "R_4_ROI-rh", "R_FOP4_ROI-rh"],
        stems=["4", "FOP4"],
        adj_360=sparse.eye(4, format="csr"),
        adj_180=sparse.eye(2, format="csr"),
        n_permutations=20,
    )
    dp4_out = ct.commitment_timing_tables(
        {("beta", "enter"): {"region_360": flat_c, "pair_180": flat_c[..., :2]}},
        {"enter": t_ct},
        np.column_stack([np.linspace(0.36, 0.52, N_SUB)] * 2),
        dp4_inputs,
    )
    assert not dp4_out["lag_regression_regional"]["reliable"].any()
    assert dp4_out["lag_regression_regional"]["slope"].isna().all()
    dm_r = np.array([-0.03, -0.02, -0.01, 0.0, 0.0, 0.01, 0.02, 0.03])
    dec_curve = np.exp(-(((t_ct[None, :] + 0.25) / 0.12) ** 2))
    dec_360 = np.zeros((N_SUB, 2, t_ct.size, 4), dtype=float)
    dec_360[:, :, :, 0] = dec_curve[:, None, :]
    dec_360[:, :, :, 1] = dec_curve[:, None, :]
    shift_targets = {
        "region_360": ["L_4_ROI-lh", "L_FOP4_ROI-lh", "R_4_ROI-rh", "R_FOP4_ROI-rh"],
        "pair_180": ["4", "FOP4"],
        "roi_pair": ["M1_S1", "operculum_control"],
    }
    shift0_reliable = {
        ("beta", rep, target, hand): (rep, target, hand) == ("roi_pair", "M1_S1", "right")
        for rep, targets in shift_targets.items()
        for target in targets
        for hand in C.COMMITMENT_TIMING_HANDS
    }
    shift_inputs = ct.TimingInputs(
        subjects=[f"H{s + 1:02d}" for s in S],
        sources=shift_targets["region_360"],
        stems=shift_targets["pair_180"],
        adj_360=sparse.eye(4, format="csr"),
        adj_180=sparse.eye(2, format="csr"),
        n_permutations=20,
        min_valid=6,
        enter_reliability=shift0_reliable,
    )
    shift_args = (
        {("beta", "decision"): {"region_360": dec_360, "pair_180": dec_360[..., :2]}},
        {"decision": t_ct},
        np.column_stack([0.44 + dm_r, 0.44 - dm_r]),
    )
    sh_out = ct.commitment_timing_tables(*shift_args, shift_inputs)
    incomplete = {k: v for k, v in shift0_reliable.items() if k[1] != "pair_180"}
    with pytest.raises(KeyError, match="lacks targets"):
        ct.commitment_timing_tables(
            *shift_args, dataclasses.replace(shift_inputs, enter_reliability=incomplete)
        )
    sh_reg = sh_out["lag_regression_regional"]
    sh_m1 = sh_reg.query(
        "representation == 'roi_pair' and target == 'M1_S1' and hand == 'right' and null_slope == 0"
    ).iloc[0]
    sh_op = sh_reg.query(
        "representation == 'roi_pair' and target == 'operculum_control' "
        "and hand == 'right' and null_slope == 0"
    ).iloc[0]
    assert sh_m1["reliable"]
    assert sh_m1["slope"] == pytest.approx(0.0, abs=1e-9)
    assert not sh_op["reliable"]
    assert np.isnan(sh_op["slope"])


def test_choice_versus_evidence_four_planted_types_exact():
    # Plant four component types on 32 deterministic trials/subject (16 crossing trials):
    # PC1 categorical choice held after commitment; PC2 filtered evidence (tau=0.2 s) continuing;
    # PC3 transient lateralized response to each token; PC4 unified choice holding after commitment.
    q_en = np.round(np.arange(-1.50, 2.001, 0.01), 6)
    q_dec = np.round(np.arange(-1.50, 2.001, 0.01), 6)
    t_enter = 2000.0
    motor_ms = 400.0
    t_commit_en = -motor_ms / 1000.0
    t_pre = [-1.35, -1.15, -0.95]
    t_post_pm = [-0.30]
    t_slow_post = [0.17 * k for k in range(1, 12)]
    t_fast_post = [0.02 * k for k in range(1, 12)]
    e_slow = np.array([*t_pre, *t_post_pm, *t_slow_post])
    e_fast = np.array([*t_pre, *t_post_pm, *t_fast_post])
    t_tok_slow = [t_enter + 1000.0 * val for val in e_slow]
    t_tok_fast = [t_enter + 1000.0 * val for val in e_fast]
    # An irregular post-press sequence and its mirror, each after both directions of the token at
    # -0.30 s: the focal direction is identifiable after the press, independent of later tokens,
    # and every token averages to zero within each speed x hand group (press-mean correction).
    post_a = (2, 2, 1, 1, 1, 2, 1, 2, 2, 2, 1)
    post_b = tuple(3 - d for d in post_a)
    tails = tuple((first, *post) for post in (post_a, post_b) for first in (1, 2))
    rows = []
    tt_map = {C.FAST_CONDITION: [], C.SLOW_CONDITION: []}
    idx_map = {C.FAST_CONDITION: [], C.SLOW_CONDITION: []}
    trial_dirs = []
    trial_e = []
    for cond in C.TASK_CONDITIONS:
        e_vec = e_fast if cond == C.FAST_CONDITION else e_slow
        tt_vec = t_tok_fast if cond == C.FAST_CONDITION else t_tok_slow
        t_idx = 1
        for side in (1, 2):
            other = 2 if side == 1 else 1
            for pre_seq in ((other, side, side), (side, side, side)):
                for tail in tails:
                    dirs = (*pre_seq, *tail)
                    rows.append(
                        {
                            "condition": cond,
                            "run": 1,
                            "nTrialIndex": t_idx,
                            "choice_side": side,
                            "primary_analysis_eligible": True,
                            "design_time_alignment_valid": True,
                            "token_log_short": False,
                            "motor_baseline_ms": motor_ms,
                            "token_directions": "".join(str(d) for d in dirs),
                        }
                    )
                    tt_map[cond].append(tt_vec)
                    idx_map[cond].append(t_idx)
                    trial_dirs.append(np.array([1.0 if d == 1 else -1.0 for d in dirs]))
                    trial_e.append(e_vec)
                    t_idx += 1
    trials = pd.DataFrame(rows)
    beh = {
        (cond, 1): pd.DataFrame(
            {"nTrialIndex": idx_map[cond], "tTime": tt_map[cond], "tEnterTarget": t_enter}
        )
        for cond in C.TASK_CONDITIONS
    }
    events = tk.prepare_token_events(trials, beh, q_en, shift_s=0.0)
    zero_sent = {name: np.zeros((len(trials), q_en.size), dtype=float) for name in C.SENTINEL_NAMES}
    eye_cov = tk.prepare_eye_covariates(zero_sent, trials, events)

    def _build_four(t_axis: np.ndarray, offset_s: float) -> np.ndarray:
        n_tr = len(trials)
        out = np.zeros((n_tr, t_axis.size, 4), dtype=float)
        after_c = t_axis >= (t_commit_en + offset_s) - 1e-9
        for i in range(n_tr):
            hand = 1.0 if trials.loc[i, "choice_side"] == 1 else -1.0
            tk_t = trial_e[i] + offset_s
            dt = t_axis[:, None] - tk_t[None, :]
            efilt = (
                np.where(dt >= -1e-9, np.exp(-np.maximum(dt, 0.0) / 0.2), 0.0) * trial_dirs[i]
            ).sum(axis=1)
            pulse = (np.exp(-(((dt - 0.08) / 0.015) ** 2)) * trial_dirs[i]).sum(axis=1)
            out[i, :, 0] = np.where(after_c, 2.0 * hand, 0.0)
            out[i, :, 1] = efilt
            out[i, :, 2] = pulse
            out[i, :, 3] = np.where(after_c, 2.0 * hand, efilt)
        return out

    base_en = _build_four(q_en, 0.0)
    base_dec = _build_four(q_dec, -t_commit_en)
    scales = 1.0 + 0.02 * S
    pc_subs = [
        tk.subject_token_kernels(
            scales[s] * base_en, trials, events, eye_covariates=eye_cov, include_lead=True
        )
        for s in S
    ]
    pc_stacked = {
        "betas": {p: np.stack([r["betas"][p] for r in pc_subs]) for p in events["periods"]},
        "lead_betas": {
            p: np.stack([r["lead_betas"][p] for r in pc_subs]) for p in C.TOKEN_KERNEL_PERIODS
        },
        "n_events": {
            p: np.array([r["n_events"][p] for r in pc_subs], dtype=int)
            for p in C.TOKEN_KERNEL_PERIODS
        },
        "n_correction_excluded": {
            p: np.array([r["n_correction_excluded"][p] for r in pc_subs], dtype=int)
            for p in C.TOKEN_KERNEL_PERIODS
        },
        "n_epoch_excluded": np.array([r["n_epoch_excluded"] for r in pc_subs], dtype=int),
    }
    lags = events["lags"]
    n_lag = lags.size
    dummy_band = {
        "betas": {p: np.zeros((N_SUB, n_lag, 4)) for p in C.TOKEN_KERNEL_PERIODS},
        "betas_without_eye": {p: np.zeros((N_SUB, n_lag, 4)) for p in C.TOKEN_KERNEL_PERIODS},
        "n_events": pc_stacked["n_events"],
        "n_correction_excluded": pc_stacked["n_correction_excluded"],
        "n_epoch_excluded": pc_stacked["n_epoch_excluded"],
    }
    n4_inputs = tk.KernelInputs(
        subjects=[f"H{s + 1:02d}" for s in S],
        sources=["L_4_ROI-lh", "L_FOP4_ROI-lh", "R_4_ROI-rh", "R_FOP4_ROI-rh"],
        stems=["4", "FOP4"],
        adj_360=sparse.eye(4, format="csr"),
        adj_180=sparse.eye(2, format="csr"),
        stream="dss",
        replicated={"beta": [1, 2, 3, 4]},
        display_signs={("beta", c): 1.0 for c in (1, 2, 3, 4)},
        n_permutations=40,
    )
    tk_out = tk.token_kernel_tables(
        {"beta": dummy_band}, dummy_band, lags, n4_inputs, pc_by_band={"beta": pc_stacked}
    )
    ce = tk_out["pc_choice_evidence_tests"].set_index(["component", "coefficient", "period"])
    drop_lags = lags[(lags >= -1e-9) & (lags <= 0.50 + 1e-9)]
    exp_pulse = float(scales.mean() * np.exp(-(((drop_lags - 0.08) / 0.015) ** 2)).mean())
    # The filtered evidence is 1 at token onset, one of the samples up to the token.
    before_token = 1.0 / np.sum(lags <= 1e-9)
    exp_efilt_pm = float(scales.mean() * (np.exp(-drop_lags / 0.2).mean() - before_token))
    exp_lead_pm = float(scales.mean() * np.exp(-(1.05 + drop_lags) / 0.2).mean())

    # PC1: categorical choice held after commitment -> focal=0 and lead=0 in all three periods.
    for coeff in C.CHOICE_EVIDENCE_COEFFICIENTS:
        for period in C.CHOICE_EVIDENCE_PERIODS:
            assert ce.loc[(1, coeff, period), "mean"] == pytest.approx(0.0, abs=1e-9)

    # PC2: filtered evidence continuing after commitment -> exact post_premove focal & lead,
    # positive focal & lead across periods, and exact D/R definition.
    assert ce.loc[(2, "focal", "post_premove"), "mean"] == pytest.approx(exp_efilt_pm, abs=1e-9)
    assert ce.loc[(2, "lead", "post_premove"), "mean"] == pytest.approx(exp_lead_pm, abs=1e-9)
    assert ce.loc[(2, "focal", "pre"), "mean"] > 0.0
    assert ce.loc[(2, "focal", "after_press_slow"), "mean"] > 0.0
    assert ce.loc[(2, "lead", "pre"), "mean"] > 0.0
    assert ce.loc[(2, "lead", "after_press_slow"), "mean"] > 0.0
    pm_row = ce.loc[(2, "focal", "post_premove")]
    exp_dr = max(abs(pm_row["ci90_low"]), abs(pm_row["ci90_high"])) / abs(
        ce.loc[(2, "focal", "pre"), "mean"]
    )
    assert pm_row["d_over_r"] == pytest.approx(exp_dr, abs=1e-12)

    # PC3: transient lateralized token response -> pulse focal, zero lead in all periods. After the
    # press the pulse of the previous token, 170 ms earlier, falls in the level before the token.
    for period in C.CHOICE_EVIDENCE_PERIODS:
        rel = 0.1 if period == "after_press_slow" else 1e-9
        assert ce.loc[(3, "focal", period), "mean"] == pytest.approx(exp_pulse, rel=rel)
        assert ce.loc[(3, "lead", period), "mean"] == pytest.approx(0.0, abs=1e-9)

    # PC4: unified choice building with evidence until commitment then holding.
    assert ce.loc[(4, "focal", "pre"), "mean"] == pytest.approx(
        ce.loc[(2, "focal", "pre"), "mean"], abs=1e-9
    )
    assert ce.loc[(4, "lead", "pre"), "mean"] == pytest.approx(
        ce.loc[(2, "lead", "pre"), "mean"], abs=1e-9
    )
    for period in ("post_premove", "after_press_slow"):
        assert ce.loc[(4, "focal", period), "mean"] == pytest.approx(0.0, abs=1e-9)
        assert ce.loc[(4, "focal", period), "d_over_r"] == pytest.approx(0.0, abs=1e-9)
        assert ce.loc[(4, "lead", period), "mean"] == pytest.approx(0.0, abs=1e-9)

    # N3 crossing test across all four planted component types.
    cr_subs = [
        ss.subject_crossing_curves(
            (scales[s] * base_dec)[None, ...],
            {"beta": 0},
            trials,
            beh,
            q_dec,
            shift_s=0.0,
        )
        for s in S
    ]
    cr_out = ss.crossing_test_tables(
        cr_subs,
        cr_subs[0]["times"],
        {"beta": [1, 2, 3, 4]},
        {("beta", c): 1.0 for c in (1, 2, 3, 4)},
        n_permutations=40,
    )
    cr_sum = cr_out["crossing_summary"].drop_duplicates("component").set_index("component")
    assert int(cr_sum.loc[1, "n_subjects_excluded"]) == 0
    assert cr_sum.loc[1, "mean_n_trials"] == pytest.approx(16.0, abs=1e-12)
    assert cr_sum.loc[1, "pre_mean"] == pytest.approx(0.0, abs=1e-9)
    # Exact analytical pre-crossing mean of e_filt on [-0.40, -0.05] for [-1 at -0.40, +1 at -0.20].
    t_pre_win = cr_subs[0]["times"]
    t_pre_win = t_pre_win[(t_pre_win >= -0.40 - 1e-9) & (t_pre_win <= -0.05 + 1e-9)]
    ef_pre = -np.exp(-(t_pre_win + 0.40) / 0.2) + np.where(
        t_pre_win >= -0.20 - 1e-9, np.exp(-np.maximum(t_pre_win + 0.20, 0.0) / 0.2), 0.0
    )
    exp_cr_pre = float(scales.mean() * ef_pre.mean())
    assert exp_cr_pre < 0.0
    assert cr_sum.loc[2, "pre_mean"] == pytest.approx(exp_cr_pre, abs=1e-9)
    assert cr_sum.loc[4, "pre_mean"] == pytest.approx(exp_cr_pre, abs=1e-9)
    # Curves: one row per component and sample; the categorical choice stays at 0 before
    # commitment; the visual transient follows each token (-1 at the early leader, +1 next).
    cr_curves = cr_out["crossing_curves"]
    grid = cr_subs[0]["times"]
    assert len(cr_curves) == 4 * grid.size
    assert (cr_curves["n_subjects"] == N_SUB).all()
    pc1_curve = cr_curves.query("component == 1")["mean_score"].to_numpy()
    np.testing.assert_allclose(pc1_curve, 0.0, atol=1e-9)
    pc3 = cr_curves.query("component == 3").set_index("t_s")["mean_score"]
    assert pc3.loc[-0.32] == pytest.approx(-scales.mean(), abs=1e-9)
    assert pc3.loc[-0.12] == pytest.approx(scales.mean(), abs=1e-9)


def _synthetic_pretrial_features() -> pd.DataFrame:
    """Two-run synthetic raw trial features covering all four classes and exact local exclusions."""
    rng = np.random.default_rng(19)
    rows: list[dict[str, Any]] = []
    # Fast run 1 (24 trials): error at idx=2 (run-start E-2), idx=4/6 (E-2 error),
    # idx=10 (E-2=idx8 invalid dt), and clean errors at idx=14, 18, 22 -> 3 retained triplets.
    fast_err = {2, 4, 6, 10, 14, 18, 22}
    slow_err = {5, 11, 17, 21}
    tid = 0
    for cond, err_set in ((C.FAST_CONDITION, fast_err), (C.SLOW_CONDITION, slow_err)):
        for idx in range(1, 25):
            is_err = idx in err_set
            invalid_e2 = cond == C.FAST_CONDITION and idx == 8
            cls = 2 if idx % 3 == 0 else (idx % 4)
            side = 1 if (idx + idx // 3 + (1 if cond == C.SLOW_CONDITION else 0)) % 2 == 0 else 2
            dt = np.nan if invalid_e2 else float(600.0 + 35.0 * idx + rng.uniform(-20.0, 20.0))
            tok = "1" * 10 + "2" * 5 if (idx // 2) % 2 == 0 else "2" * 10 + "1" * 5
            rows.append(
                {
                    "subject": "H01",
                    "trial_id": f"t{tid}",
                    "condition": cond,
                    "run": 1,
                    "run_trial_index": idx,
                    "is_started": True,
                    "primary_analysis_eligible": not invalid_e2,
                    "isCorrect": not is_err,
                    "choice_side": side,
                    "dt_ms": dt,
                    "trial_class": cls,
                    "initial_time_ms": float(1000.0 * idx),
                    "token_directions": tok,
                }
            )
            tid += 1
    return pd.DataFrame(rows)


def test_pretrial_history_designs_and_firth_exact():
    feats = _synthetic_pretrial_features()
    hist = pt.prepare_pretrial_history(feats[["trial_id"]].copy(), feats, "H01")
    # Fast errors: 2 (run-start), 4/6 (E-2 err), 10 (E-2 invalid), 14/18/22 + Slow 5/11/17/21 clean.
    assert [
        hist["counts"][k] for k in ("local_candidates", "local_run_start", "local_e2_error")
    ] == [11, 1, 2]
    assert [
        hist["counts"][k] for k in ("local_e2_invalid", "local_retained", "local_meg_usable")
    ] == [1, 7, 7]

    times, win = np.round(np.arange(-0.5, 0.01, 0.05), 4), C.PRETRIAL_PRIMARY_WINDOW_S
    n_tr, rng, reg_rows = len(feats), np.random.default_rng(23), hist["reg_rows"]
    # Realistic MEG volt-scale EOG (~1e-5 V) to verify Firth standardization and convergence.
    veog = rng.normal(0.0, 1.5e-5, (n_tr, times.size))
    heog = np.broadcast_to(rng.normal(0.0, 1.2e-5, n_tr)[:, None], (n_tr, times.size)).copy()
    z = np.zeros_like(veog)
    eye_by_w, sent_res = pt.subject_pretrial_sentinels(
        {"veog": veog, "heog": heog, "rim_65_100": z, "rim_110_140": z}, hist, times, (win,)
    )
    eye_rms, heog_s = eye_by_w[win]["rms"], eye_by_w[win]["heog_signed"]
    x_pe = np.column_stack([np.ones(reg_rows.size), hist["reg_base"], eye_rms[reg_rows]])
    q_pe, _ = np.linalg.qr(x_pe)
    h_eff = heog_s.copy()
    h_eff[reg_rows] -= q_pe @ (q_pe.T @ h_eff[reg_rows])
    z_indep = rng.normal(0.0, 0.5, n_tr)
    q_ph, _ = np.linalg.qr(np.column_stack([x_pe, h_eff[reg_rows]]))
    z_indep[reg_rows] -= q_ph @ (q_ph.T @ z_indep[reg_rows])

    prev_err, prev_right = np.zeros(n_tr), np.zeros(n_tr)
    prev_err[reg_rows] = hist["reg_base"][:, 0]
    prev_right[reg_rows] = hist["reg_base"][:, 1]
    eye_conf = 2.0e5 * eye_rms[:, 0] + 1.5e5 * eye_rms[:, 1]
    y_360 = np.zeros((n_tr, 4), dtype=float)
    y_360[:, 0] = 1.5 * prev_err + 1.2 * prev_right + eye_conf + 3.0e5 * h_eff + z_indep
    y_360[:, 2] = 1.5 * prev_err + eye_conf
    p_r, n_r = hist["local_prev_rows"], hist["local_next_rows"]
    y_360[n_r, 1] = (
        y_360[p_r, 1]
        + 0.8
        + 1.5e5 * (eye_rms[n_r, 0] - eye_rms[p_r, 0])
        - 1.0e5 * (eye_rms[n_r, 1] - eye_rms[p_r, 1])
    )
    band_out = pt.subject_pretrial_band(
        np.broadcast_to(y_360[:, :, None], (n_tr, 4, times.size)).copy(),
        hist,
        {win: {"rms": eye_rms, "heog_signed": h_eff}},
        times,
        (win,),
        {"M1_S1": np.array([0]), "operculum_control": np.array([1])},
        pca_weights=np.array([[1.0, 0.0, 0.0, 0.0]]),
        pca_col_order=[0, 1, 2, 3],
        fit_choice=True,
    )
    w_out = band_out["windows"][win]
    assert w_out["post_error_360"][[0, 2]] == pytest.approx([1.5, 1.5], abs=1e-5)
    assert w_out["post_error_pc"][0] == pytest.approx(1.5, abs=1e-5)
    assert w_out["error_neighbors_360"][1] == pytest.approx(0.8, abs=1e-5)
    assert w_out["prev_hand_180"][0] == pytest.approx(1.2, abs=1e-5)
    f_rows = hist["firth_rows"]
    p_f = (y_360[:, 0] - y_360[:, 2])[f_rows]
    z_p = (p_f - p_f.mean()) / p_f.std(ddof=0)
    z_eye = np.column_stack(
        [
            (col - col.mean()) / col.std(ddof=0)
            for col in (eye_rms[f_rows, 0], eye_rms[f_rows, 1], h_eff[f_rows])
        ]
    )
    x_all = np.column_stack([np.ones(f_rows.size), z_p, hist["firth_covs"], z_eye])
    exp_all = firth_logistic(x_all, hist["firth_choice_right"])
    assert band_out["choice"][win]["all"]["converged"]
    assert band_out["choice"][win]["all"]["beta"] == pytest.approx(exp_all["params"][1], abs=1e-9)
    assert band_out["choice"][win]["ambiguous"]["converged"]
    assert sent_res["effects"][win, "prev_hand"].shape == (len(C.PRETRIAL_SENTINEL_NAMES),)


def test_individual_diffs_tables_exact():
    subs = [f"H{s + 1:02d}" for s in S]
    dt_ms, u_true, prof_beh, ssm_orig, ssm_exp, naming, projs, run_base, k_df, inputs = (
        _synthetic_individual_diffs_inputs(subs, perturb_last=1.5, boundary_hit_first=True)
    )
    out = ind.individual_diffs_tables(
        prof_beh, ssm_orig, ssm_exp, naming, projs, run_base, k_df, ["beta"], inputs
    )
    conf = out["confirmatory_correlations"].set_index(["fit_configuration", "predictor", "target"])
    # Exact OLS slope & leave-one-out influence on (mean_dt_ms, U).
    full_u = ols_slope_summary(dt_ms, u_true, null_slope=0.0)
    loo_u = ols_slope_summary(dt_ms[:-1], u_true[:-1], null_slope=0.0)
    row_u = conf.loc[("original", "mean_dt_ms", "U")]
    assert row_u["slope"] == pytest.approx(full_u["slope"], abs=1e-12)
    assert row_u["loo_influence_subject"] == "H08"
    assert row_u["max_abs_loo_slope_change"] == pytest.approx(
        abs(full_u["slope"] - loo_u["slope"]), abs=1e-10
    )
    # Exact T and K recovery, plus expanded-bounds boundary-hit count & unchanged non-urgency rows.
    assert conf.loc[("original", "mean_dt_ms", "T"), "slope"] == pytest.approx(0.001, abs=1e-10)
    assert conf.loc[("original", "mean_dt_ms", "K"), "slope"] == pytest.approx(0.003, abs=1e-10)
    s_orig = conf.loc[("original", "sat_adjustment_ms", "S")]
    assert s_orig["band"] == "beta" and int(s_orig["component"]) == 1
    assert s_orig["slope"] == pytest.approx(0.01, abs=1e-10)
    exp_cfg = C.INDIVIDUAL_DIFFS_EXPANDED_CONFIG
    assert conf.loc[(exp_cfg, "mean_dt_ms", "T"), "slope"] == pytest.approx(0.001, abs=1e-10)
    assert (
        conf.loc[(exp_cfg, "urgency_rate", "T"), "slope"]
        != conf.loc[("original", "urgency_rate", "T"), "slope"]
    )
    prof_out = out["individual_neural_profile"]
    exp_hits = prof_out.query("fit_configuration == @exp_cfg and measure == 'urgency_rate'")
    assert exp_hits["n_urgency_boundary_hits"].tolist() == [1] + [0] * (N_SUB - 1)
    assert out["exploratory_correlations"].empty

    # Fallback from missing primary choice to primary evidence for S.
    naming_ev = naming.replace({"choice": "evidence"})
    out_ev = ind.individual_diffs_tables(
        prof_beh, ssm_orig, None, naming_ev, projs, run_base, k_df, ["beta"], inputs
    )
    s_ev = (
        out_ev["confirmatory_correlations"]
        .query("predictor == 'sat_adjustment_ms' and target == 'S'")
        .iloc[0]
    )
    assert s_ev["source_label"] == "evidence" and s_ev["slope"] == pytest.approx(0.01, abs=1e-10)

    # log10 cell: U and T unavailable, NaN p/q, stricter 12-slot BH padding with p=1.
    in_log = dataclasses.replace(inputs, measure="log10")
    out_log = ind.individual_diffs_tables(
        prof_beh, ssm_orig, None, naming, projs, None, k_df, ["beta"], in_log
    )
    c_log = out_log["confirmatory_correlations"]
    ut = c_log.loc[c_log["target"].isin(("U", "T"))]
    assert (~ut["available"]).all()
    assert (ut["unavailable_reason"] == "unavailable_in_log10_cell").all()
    assert ut["p"].isna().all() and ut["q_fdr"].isna().all()
    pad_p = np.where(c_log["available"], c_log["p"].to_numpy(float), 1.0)
    exp_q = stats.false_discovery_control(pad_p)
    np.testing.assert_allclose(
        c_log.loc[c_log["available"], "q_fdr"].to_numpy(float),
        exp_q[c_log["available"].to_numpy(bool)],
        atol=1e-12,
    )
    assert "region_360" not in set(out_log["regional_pretrial_correlations"]["representation"])
    assert "region_360" in set(out["regional_pretrial_correlations"]["representation"])


def test_individual_diffs_exploratory_alpha_exact():
    subs = [f"H{s + 1:02d}" for s in S]
    _, _, prof_beh, ssm_orig, ssm_exp, naming, projs, run_base, k_df, inputs = (
        _synthetic_individual_diffs_inputs(subs)
    )
    out_base = ind.individual_diffs_tables(
        prof_beh, ssm_orig, ssm_exp, naming, projs, run_base, k_df, ["beta"], inputs
    )
    in_alpha = dataclasses.replace(inputs, include_alpha_exploratory=True)
    out_alpha = ind.individual_diffs_tables(
        prof_beh, ssm_orig, ssm_exp, naming, projs, run_base, k_df, ["beta"], in_alpha
    )
    expl = out_alpha["exploratory_correlations"]
    assert list(expl.columns) == list(out_alpha["confirmatory_correlations"].columns)
    assert len(expl) == len(C.INDIVIDUAL_DIFFS_PREDICTORS)
    assert (expl["band"] == "alpha").all() and (expl["component"] == 3).all()
    assert expl.loc[expl["predictor"].eq("mean_dt_ms"), "slope"].iloc[0] == pytest.approx(
        0.05, abs=1e-10
    )
    # Beta S reads beta (slope 0.01 on sat_adjustment_ms), and the 12 confirmatory q_fdr values
    # are identical with and without the 3 exploratory alpha tests.
    s_beta = out_alpha["confirmatory_correlations"].query(
        "fit_configuration == 'original' and predictor == 'sat_adjustment_ms' and target == 'S'"
    )
    assert s_beta["band"].iloc[0] == "beta" and s_beta["slope"].iloc[0] == pytest.approx(
        0.01, abs=1e-10
    )
    np.testing.assert_allclose(
        out_alpha["confirmatory_correlations"]["q_fdr"].to_numpy(float),
        out_base["confirmatory_correlations"]["q_fdr"].to_numpy(float),
        atol=1e-12,
    )
    prof_alpha = out_alpha["individual_neural_profile"].query(
        "measure_kind == 'target' and measure == @C.INDIVIDUAL_DIFFS_ALPHA_TARGET"
    )
    assert len(prof_alpha) == N_SUB and (prof_alpha["band"] == "alpha").all()


@pytest.mark.parametrize(
    ("tail", "shift", "sign", "alpha"),
    [(0, 3.0, 1, 0.025), (1, 3.0, 1, 0.05), (-1, -3.0, -1, 0.05)],
)
def test_cluster_rows_over_time_exact(tail: int, shift: float, sign: int, alpha: float):
    offsets, times = np.linspace(-0.35, 0.35, 8), np.arange(8) / 10
    data = offsets[:, None] + np.zeros((8, 8))
    data[:, 2:5] += shift
    data[:, 3] += sign
    data = np.vstack([data, np.full(8, np.nan)])
    rows = lat.cluster_rows(
        data, times, {"band": "beta"}, np.random.SeedSequence(0), 1, tail=tail, n_permutations=200
    )
    sem = offsets.std(ddof=1) / np.sqrt(8)
    expected = {
        "band": "beta",
        "n_subjects": 8,
        "cluster_forming_t": (tail or 1) * stats.t.isf(alpha, 7),
        "cluster_idx": 1,
        "t_start_s": 0.2,
        "t_end_s": 0.4,
        "peak_t_s": 0.3,
        "mean_diff": sign * 10 / 3,
        "cluster_mass": sign * 10 / sem,
    }
    assert len(rows) == 1 and rows[0]["p_cluster"] <= 0.02
    assert {key: rows[0][key] for key in expected} == pytest.approx(expected)


def test_cluster_rows_over_space_and_without_cluster():
    offsets, labels = np.linspace(-0.35, 0.35, 8), ["L_4_ROI", "L_1_ROI", "R_4_ROI"]
    adjacency = sparse.csr_array([[0, 1, 0], [1, 0, 0], [0, 0, 0]])
    space = {"adjacency": adjacency, "space_labels": labels, "n_permutations": 200}
    data = offsets[:, None, None] + np.zeros((8, 4, 3))
    data[:, 1:3, :2] += 3.0
    data[:, 2, 1] += 1.0
    seed, times = np.random.SeedSequence(0), np.arange(4) / 10
    (row,) = lat.cluster_rows(data, times, {}, seed, 1, **space)
    assert (row["n_regions"], row["peak_region"], row["regions"]) == (
        2,
        "L_1_ROI",
        "L_4_ROI;L_1_ROI",
    )
    assert (row["t_start_s"], row["t_end_s"], row["peak_t_s"]) == (0.1, 0.2, 0.2)
    (row,) = lat.cluster_rows(data[:, 0], None, {}, seed, 1, **space)
    assert (row["cluster_idx"], row["n_regions"], row["p_cluster"]) == (0, 0, 1.0)
    (row,) = lat.cluster_rows(data[:1, 0], None, {}, seed, 1, **space)
    assert row["n_subjects"] == 1 and np.isnan(row["p_cluster"])


LAG_TIMES = np.round(np.arange(-1.2, 0.801, 0.01), 6)


def _bumps(shifts: np.ndarray) -> np.ndarray:
    """One Gaussian bump per participant, centred on its shift in seconds."""
    return np.exp(-(((LAG_TIMES - shifts[:, None]) / 0.12) ** 2))[..., None]


def test_lag_recovers_each_shift_and_leaves_out_a_missing_curve():
    shifts = np.r_[-0.08, -0.04, 0.0, 0.04, 0.08, np.zeros(15)]
    curves = _bumps(shifts)
    curves[-1] = np.nan
    out = ct.leave_one_out_lag(curves, LAG_TIMES)
    np.testing.assert_allclose(out["lags"][:-1, 0], shifts[:-1], atol=1e-9)
    assert np.isnan([out["lags"][-1, 0], out["peak_correlation"][-1, 0]]).all()
    np.testing.assert_array_equal(out["valid"][:, 0], np.arange(20) < 19)


def test_lag_beyond_the_search_is_at_edge_and_not_valid():
    shifts = np.r_[0.35, np.zeros(19)]
    out = ct.leave_one_out_lag(_bumps(shifts), LAG_TIMES)
    assert out["lags"][0, 0] == pytest.approx(C.COMMITMENT_TIMING_MAX_LAG_S)
    np.testing.assert_array_equal(out["at_edge"][:, 0], shifts > 0)
    np.testing.assert_array_equal(out["valid"][:, 0], shifts == 0)


def test_lag_of_a_periodic_curve_is_tied_and_not_valid():
    curves = np.repeat(np.cos(2 * np.pi * LAG_TIMES / 0.2)[None, :, None], 4, axis=0)
    out = ct.leave_one_out_lag(curves, LAG_TIMES)
    assert out["tied"].all()
    assert not out["valid"].any()


def _covariate_chain() -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Four targets in a chain with slopes -1, -1, 0, 0 and one missing value in ``r0``."""
    x = np.linspace(0.35, 0.55, 16)
    y = np.outer(x, [-1.0, -1.0, 0.0, 0.0]) + 0.002 * np.cos(np.arange(16) * 1.7)[:, None]
    y[4, 0] = np.nan
    adjacency = sparse.csr_array(np.eye(4, k=1) + np.eye(4, k=-1))
    settings = {"adjacency": adjacency, "space_labels": ["r0", "r1", "r2", "r3"]}
    return y, x, {**settings, "n_permutations": 200, "seed_seq": np.random.SeedSequence(3)}


@pytest.mark.parametrize(("null_slope", "members"), [(0.0, [0, 1]), (-1.0, [2, 3])])
def test_covariate_cluster_holds_the_targets_off_the_null_slope(null_slope, members):
    y, x, settings = _covariate_chain()
    table = lat.covariate_cluster_table(y, x, **settings, null_slope=null_slope)
    (row,) = table.to_dict("records")
    ok = np.isfinite(y)
    fits = [stats.linregress(x[ok[:, m]], y[ok[:, m], m]) for m in members]
    assert row["regions"] == ";".join(f"r{m}" for m in members)
    assert row["n_regions"] == 2
    assert row["mean_slope"] == pytest.approx(np.mean([fit.slope for fit in fits]))
    mass = sum((fit.slope - null_slope) / fit.stderr for fit in fits)
    assert row["cluster_mass"] == pytest.approx(mass)
    assert row["p_cluster"] == pytest.approx(1 / 201)


def test_opposite_slopes_and_untested_targets_separate_covariate_clusters():
    y, x, settings = _covariate_chain()
    y = y[:, [1, 1, 1, 1]] * [1, -1, -1, -1]
    mask = np.array([True, True, False, True])
    table = lat.covariate_cluster_table(y, x, **settings, valid_mask=mask)
    assert table["regions"].tolist() == ["r1", "r3", "r0"]
    assert table["cluster_idx"].tolist() == [1, 2, 3]


@pytest.mark.parametrize(
    ("valid_mask", "forming_t", "p_cluster"),
    [
        pytest.param([False, False, True, True], stats.t.ppf(0.975, 14), 1.0, id="no cluster"),
        pytest.param([False] * 4, np.nan, np.nan, id="no target to test"),
    ],
)
def test_covariate_table_without_a_cluster_has_one_row(valid_mask, forming_t, p_cluster):
    y, x, settings = _covariate_chain()
    table = lat.covariate_cluster_table(y, x, **settings, valid_mask=np.array(valid_mask))
    (row,) = table.to_dict("records")
    assert (row["cluster_idx"], row["n_regions"], row["regions"]) == (0, 0, "")
    values = [row["cluster_forming_t"], row["p_cluster"], row["cluster_mass"]]
    np.testing.assert_allclose(values, [forming_t, p_cluster, np.nan])
