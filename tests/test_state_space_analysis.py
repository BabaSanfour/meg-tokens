"""State-space statistics on one synthetic data set whose answers are known."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from meg_tokens.analysis import state_space_stats as ss
from meg_tokens.cli.main import build_parser
from meg_tokens.core import StateSpaceAnalysisConfig, constants as C

N_SUB, S, CELL, NAMED = 8, np.arange(8), "dss_sloreta", {"beta": [1]}
TIMES = {"enter": np.linspace(-1, 0, 21), "decision": np.linspace(-0.5, 0, 6)}
TIMES["go"] = np.linspace(-0.5, -0.2, 4)
LABELS = {("beta", 1): "urgency"}
LOADINGS = {"beta": np.array([[0.9, 0.4, 0, 0], [0, 0, 0.9, 0.4]])}
SOURCES = {"beta": ["L_4_ROI-lh", "R_4_ROI-rh", "L_V1_ROI-lh", "R_V1_ROI-rh"]}


def records(rl_shift: float = 0.0) -> list[dict]:
    """Eight participants; 72 correct trials each (speed x class x side x 600 to 1100 ms).

    Enter lock, PC1: slope 2 + 0.02 s, plus (rl_shift + 0.02 (-1)^s) / 2 on right-hand and
    minus that on left-hand choices, plus 0.01 (-1)^(s // 2) on Easy and minus that on
    Misleading trials. PC2: slope 0.5 (-1)^s. Decision lock, PC1: (3 + 0.1 s) log(dt, s)
    + (0.4 + 0.05 s) on Fast trials. Go lock: zero.
    """
    grid = [C.TASK_CONDITIONS, C.TRIAL_CLASSES, (1, 2), np.arange(600.0, 1200.0, 100.0)]
    names = ["condition", "trial_class_name", "choice_side", "dt_ms"]
    tr = pd.MultiIndex.from_product(grid, names=names).to_frame(index=False)
    tr = tr.assign(primary_analysis_eligible=True, isCorrect=True, trial_id=tr.index.astype(str))
    side = np.where(tr["choice_side"].eq(1), 0.5, -0.5)
    em = tr["trial_class_name"].map({"easy": 1.0, "ambiguous": 0.0, "misleading": -1.0}).to_numpy()
    fast, log_dt = tr["condition"].eq("Fast").to_numpy(float), np.log(tr["dt_ms"].to_numpy() / 1e3)
    out = []
    for s in S:
        rise = 2.0 + 0.02 * s + (rl_shift + 0.02 * (-1) ** s) * side + 0.01 * (-1) ** (s // 2) * em
        sc = {lk: np.zeros((1, len(tr), t.size, 2)) for lk, t in TIMES.items()}
        sc["enter"][0, :, :, 0] = np.outer(rise, TIMES["enter"])
        sc["enter"][0, :, :, 1] = 0.5 * (-1) ** s * TIMES["enter"]
        sc["decision"][0, :, :, 0] = ((3.0 + 0.1 * s) * log_dt + (0.4 + 0.05 * s) * fast)[:, None]
        rec = {f"{lk}_{k}": v for lk in TIMES for k, v in (("trials", tr), ("times", TIMES[lk]))}
        rec.update({f"{lk}_scores": v for lk, v in sc.items()}, go_trial_ids=list(tr["trial_id"]))
        out.append(dict(rec, subject=f"H{s + 1:02d}", bands=["beta"]))
    return out


def single_lock(recs: list[dict], lock: str) -> list[dict]:
    return [{**r, **{k: r[f"{lock}_{k}"] for k in ("trials", "times", "scores")}} for r in recs]


def analysis_tables(rl_shift: float = 0.0) -> dict[str, pd.DataFrame]:
    """The tables the analysis writes for PC1 and PC2 (PC1 tested as "urgency"), by path."""
    recs, tr = records(rl_shift), records()[0]["enter_trials"]
    enter, dec = (single_lock(recs, lock) for lock in ("enter", "decision"))
    key = tr.condition.map(C.CONDITION_KEYS) + "-" + tr.trial_class_name + "-"
    key = (key + tr.choice_side.map(C.SIDE_NAMES)).to_numpy()
    c12 = np.stack([[r["scores"][0][key == c].mean(0) for c in C.TWELVE_CONDITIONS] for r in enter])
    c12 = dict(times=TIMES["enter"], scores=c12, counts=np.full(c12.shape[:2], 6))
    c12["names"] = C.TWELVE_CONDITIONS
    urg = ss.evaluate_urgency_gate(CELL, {"beta": c12}, enter, {"beta": [1, 2]})
    cols = "band component evr named matched_idx matched_abs_cos rank_shift".split()
    rep = pd.DataFrame([("beta", c, 0.3 / c, True, c, 1.0, 0) for c in (1, 2)], columns=cols)
    anat, parcel = ss.compute_anatomical_loadings(CELL, LOADINGS, SOURCES, {"beta": [1, 2]})
    naming = ss.build_naming_criteria(CELL, rep, anat, urg, pd.DataFrame())
    fs = ss.compute_shared_quintile_fast_vs_slow("decision", dec, NAMED, LABELS)
    reg, slopes, bins = ss.compute_commitment_dt_regression(CELL, recs, NAMED, LABELS)
    bins = pd.concat([ss.compute_fast_slow_bins("decision", dec, NAMED, LABELS), bins])
    # Fast and Slow condition means differ by 3 +/- 0.3 from 0 to 0.2 s only.
    t, fit = np.arange(-3, 5) / 10.0, np.zeros((12, 4, 8, 1))
    fit[:, :2, (t >= 0.0) & (t <= 0.2), 0] = 3.0 + np.linspace(-0.3, 0.3, 12)[:, None, None]
    proj = {"beta": {"times": t, "fit_scores": fit, "fit_names": list(C.FIT_GROUP_QUERIES)}}
    clusters = ss.compute_lock_timecourse_clusters(
        "decision", proj, NAMED, LABELS, n_permutations=200
    )
    return {
        "components/replication_summary": rep,
        "components/anatomical_loadings": anat,
        "components/parcel_loadings": parcel,
        "components/urgency_gate_slopes": urg,
        "components/naming_criteria": naming,
        "timecourses/shared_quintile_fast_vs_slow": fs,
        "timecourses/shared_quintile_fast_vs_slow_bins": bins,
        "timecourses/commit_level_vs_dt": reg,
        "timecourses/commit_level_vs_dt_slopes": slopes,
        **{f"timecourses/lock-{lk}_clusters": clusters for lk in ("decision", *C.QUINTILE_LOCKS)},
    }


@pytest.mark.parametrize(("rl_shift", "pc1_status"), [(0.0, "primary"), (1.5, "gate_unmet")])
def test_urgency_test_names_the_component_that_rises_alike(rl_shift: float, pc1_status: str):
    tables = analysis_tables(rl_shift)
    urg = tables["components/urgency_gate_slopes"].query("component == 1")
    urg = urg.set_index("contrast_or_class")
    for label, diffs in (
        ("right_minus_left", rl_shift + 0.02 * (-1.0) ** S),
        ("easy_minus_misleading", 0.02 * (-1.0) ** (S // 2)),
    ):
        half = stats.t.ppf(0.95, N_SUB - 1) * diffs.std(ddof=1) / np.sqrt(N_SUB)
        exp = (abs(diffs.mean()) + half) / (2.0 + 0.02 * S.mean())
        assert urg.loc[label, "ci90_max_abs_over_rise"] == pytest.approx(exp, abs=1e-9)
    assert urg.loc["min_abs_t", "passed"]
    naming = tables["components/naming_criteria"].query("candidate_label == 'urgency'")
    assert naming["gate_status"].tolist() == [pc1_status, "gate_unmet"]


def test_fast_minus_slow_and_level_on_decision_time_exact():
    tables, offsets, betas = analysis_tables(), 0.4 + 0.05 * S, 3.0 + 0.1 * S
    fs = tables["timecourses/shared_quintile_fast_vs_slow"].iloc[0]
    assert (fs["window"], fs["n_subjects"]) == ("pre_500ms", N_SUB)
    p_fs, p_b = (stats.ttest_1samp(x, 0.0).pvalue for x in (offsets, betas))
    assert [fs["mean_diff"], fs["p"]] == pytest.approx([offsets.mean(), p_fs], rel=1e-6)
    reg = tables["timecourses/commit_level_vs_dt"].query("speed_scope == 'all'")
    reg, b = reg.set_index("outcome"), betas.mean()
    outcomes = ["commit_level", "pretoken_to_commit_rise", "press_level", "commit_minus_press"]
    assert reg.loc[outcomes, "mean_beta_log_dt"].tolist() == pytest.approx([b, b, 0.0, b], abs=1e-9)
    assert reg.loc["commit_level", "p"] == pytest.approx(p_b, rel=1e-6)
    assert set(tables["timecourses/commit_level_vs_dt_slopes"]["n_trials"]) == {72, 36}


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
