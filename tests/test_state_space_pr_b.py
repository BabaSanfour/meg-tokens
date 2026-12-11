"""Exact-number synthetic tests for PR-B: A5 evidence regressors, A7 frames, final naming."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from statsmodels.stats.multitest import multipletests

from meg_tokens.analysis import evidence_regressors as er, lateralization as lat
from meg_tokens.analysis import state_space_stats as ss
from meg_tokens.behavior.math import inference as inf
from meg_tokens.cli.main import build_parser
from meg_tokens.core import StateSpaceAnalysisConfig, constants as C
from meg_tokens.workflows.state_space_analysis import PR_B_TABLES

TRIAL_CLASS = C.TRIAL_CLASSES


def _trials(n: int) -> pd.DataFrame:
    dt_ms = 400.0 + 37.0 * np.arange(n)
    return pd.DataFrame(
        {
            "dt_ms": dt_ms,
            "condition": np.where(np.arange(n) % 2 == 0, "Fast", "Slow"),
            "trial_class_name": [TRIAL_CLASS[i % len(TRIAL_CLASS)] for i in range(n)],
            "choice_side": np.where(np.arange(n) % 4 < 2, 1, 2),
        }
    )


def test_balanced_lateralization_measures_and_peaks_exact() -> None:
    diff = np.array([2.0, 4.0, -1.0, -3.0])[:, None, None]
    out = lat.hemisphere_lateralization(diff, np.array([1, 1, 2, 2]), np.zeros(4, int), 2)
    assert out[0, 0, 0] == pytest.approx(2.5) and np.isnan(out[1, 0, 0])
    power = np.array([[1.0, 2.0, 5.0, 6.0], [1.0, 2.0, 5.0, 6.0]])
    m = lat.hemisphere_measures(power, np.array([1, 2]))
    assert m["contra"].tolist() == [[1.0, 2.0], [5.0, 6.0]]
    assert m["ipsi"].tolist() == [[5.0, 6.0], [1.0, 2.0]]
    assert m["contra_minus_ipsi"].tolist() == [[-4.0, -4.0], [4.0, 4.0]]
    assert m["bilateral"].tolist() == [[3.0, 4.0], [3.0, 4.0]]
    times = np.array([-0.4, -0.3, -0.2, -0.1, 0.0, 0.1])
    curve = np.array([0.0, 1.0, 2.0, 4.0, 3.0, 9.0])
    assert lat.half_peak_time(curve, times, 1.0) == pytest.approx(-0.2)
    a, b = np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.0, 3.0, 2.0, 4.0])
    assert lat.fisher_r(a, b) == pytest.approx(np.arctanh(0.8))
    assert lat.pair_difference(power[:, :, None])[:, 0].tolist() == [[-4.0, -4.0]] * 2


def test_token_sides_and_peri_token_epochs_exact() -> None:
    trials = pd.DataFrame(
        {
            "token_directions": ["1121"],
            "model_time_at_lock_zero_s": [0.0],
            "design_time_alignment_valid": [True],
        }
    )
    times = np.array([0.1, 0.25, 0.45, 0.65, 0.85])
    sides = lat.token_sides(trials, times, np.array([0.7]))
    assert sides["leading_timevarying"].tolist() == [[0, 1, 1, 1, 0]]
    assert sides["token_by_token"].tolist() == [[0, 1, 1, 2, 0]]
    meg_t = np.round(np.arange(-0.2, 1.51, 0.1), 2)
    diff = np.arange(meg_t.size, dtype=float)[None, :, None]
    ep, sd, gr, ep_t = lat.peri_token_epochs(diff, trials, meg_t, np.array([0.8]), np.zeros(1))
    # Jumps at 0.2, 0.4 and 0.6 s are at least 150 ms before the press at 0.8 s.
    assert sd.tolist() == [1, 1, 2] and gr.tolist() == [0, 0, 0]
    assert ep_t == pytest.approx(np.round(np.arange(-0.1, 0.51, 0.1), 2))
    assert ep[:, 0, 0].tolist() == [3.0, 5.0, 7.0]
    assert lat.roi_tags("4;V1;foo") == "M1_S1;visual" and lat.roi_tags("L_6d_ROI-lh") == "PMd"


def test_regressor_frames_and_lag_sampling_exact() -> None:
    trials = pd.DataFrame(
        {
            "nCorrectChoice": [1, 2],
            "choice_side": [2, 1],
            "urgency_filtered_evidence_at_decision": [0.3, 0.4],
            "urgency_logodds_filtered_evidence_at_decision": [1.0, 2.0],
            "spd": [0.7, 0.9],
        }
    )
    sc = er.commit_scalars(trials)
    assert sc["e_filt"].tolist() == pytest.approx([0.3, -0.4])
    assert sc["e_logodds"].tolist() == pytest.approx([1.0, -2.0])
    assert sc["spd"].tolist() == pytest.approx([-0.2, 0.4])
    ones = np.ones((2, 3))
    lat_in = {
        "urgency_filtered_evidence_correct": 2.0 * ones,
        "urgency_decision_variable_correct": 3.0 * ones,
        "urgency_logodds_filtered_evidence_correct": 4.0 * ones,
        "success_probability_correct": 0.75 * ones,
        "urgency_urgency": 5.0 * ones,
    }
    regs = er.spatial_regressors(trials, lat_in)
    assert regs["e_filt"][:, 0].tolist() == [2.0, -2.0] and regs["spd"][:, 0].tolist() == [
        0.25,
        -0.25,
    ]
    assert regs["u"][:, 0].tolist() == [5.0, 5.0]
    reg = np.arange(10.0).reshape(2, 5)
    out = er.lagged_samples(
        reg, np.array([0.0, 0.01]), np.array([0.02, 0.03, 0.04]), np.array([0.0, 0.01])
    )
    assert out[0, 0].tolist() == [2.0, 3.0, 4.0]
    assert out[1, 1].tolist() == [7.0, 8.0, 9.0]
    assert np.isnan(out[0, 1, 2]) and out[0, 1, :2].tolist() == [8.0, 9.0]


def test_nested_cv_recovers_true_lag_and_partial_betas_exact() -> None:
    rng = np.random.default_rng(0)
    n, t = 60, 3
    x = rng.standard_normal((2, n, t, 1))
    y = 3.0 * x[1] + 1.0
    strata = np.where(np.arange(n) % 2 == 0, "a", "b")
    fit = er.nested_cv_r2(y, x, strata, seed=7, valid=np.ones(t, bool))
    assert fit["nested"] == pytest.approx(np.ones((t, 1)), abs=1e-10)
    assert fit["fixed"][1] == pytest.approx(np.ones((t, 1)), abs=1e-10)
    assert (fit["fixed"][0] < 0.5).all() and fit["lag_idx"].tolist() == [[1]] * 5
    joint = np.concatenate([x[1], rng.standard_normal((n, t, 1))], axis=2)[None]
    beta = er.partial_betas(y, joint)
    assert beta[0, :, 0, 0] == pytest.approx(np.ones(t), abs=1e-10)
    assert beta[0, :, 0, 1] == pytest.approx(np.zeros(t), abs=1e-10)
    reg = np.arange(20.0)[None]
    prof = er.decile_profile(reg, 2.0 * reg[..., None])
    assert prof[:, 0].tolist() == [0.5 + 2 * i for i in range(10)]
    assert prof[:, 1].tolist() == [1.0 + 4 * i for i in range(10)]


def test_log_dt_slope_vector_and_side_covariate_exact() -> None:
    meta = _trials(16)
    log_dt = np.log(meta["dt_ms"] / 1000.0).to_numpy()
    fast = meta["condition"].eq("Fast").to_numpy(float)
    left = meta["choice_side"].eq(2).to_numpy(float)
    y = np.column_stack([2.0 * log_dt + 0.5 * fast, -1.0 * log_dt + 3.0 * left])
    assert ss.fit_log_dt_slope(y[:, :1], meta, include_speed=True) == pytest.approx([2.0])
    slopes = ss.fit_log_dt_slope(y, meta, include_speed=True, include_side=True)
    assert slopes == pytest.approx([2.0, -1.0], abs=1e-10)
    vals = np.array([0.1, 0.2, 0.4, 0.3, 0.5])
    assert inf.wilcoxon_signed_rank_p(vals, alternative="greater") == pytest.approx(1 / 32)


def _naming() -> pd.DataFrame:
    rows = []
    for comp, evr in ((1, 0.3), (2, 0.2)):
        for cand in C.COMPONENT_CANDIDATE_LABELS:
            rows.append(
                {
                    "cell": "dss_sloreta",
                    "band": "beta",
                    "component": comp,
                    "evr": evr,
                    "replicated": True,
                    "candidate_label": cand,
                    "anat_pass": True if cand == "choice" else pd.NA,
                    "choice_rl_pass": True if cand == "choice" else pd.NA,
                    "choice_err_ch_pass": True if cand == "choice" else pd.NA,
                    "choice_a7_pass": pd.NA,
                    "evidence_spd_pass": pd.NA,
                    "evidence_efilt_pass": pd.NA,
                    "gate_pass": (comp == 1) if cand == "urgency" else pd.NA,
                    "gate_rank_t": {"urgency": 9.0, "choice": 2.0 + comp}.get(cand, np.nan),
                    "rank_among_passers": 1 if (cand, comp) == ("urgency", 1) else pd.NA,
                    "gate_status": "primary"
                    if (cand, comp) == ("urgency", 1)
                    else ("gate_unmet" if cand == "urgency" else "provisional_pending_a5_a7"),
                    "assigned_quoted_label": "urgency" if (cand, comp) == ("urgency", 1) else "",
                    "assigning_test": C.ASSIGNING_TESTS["urgency"] if cand == "urgency" else "",
                    "visual_check_status": "pending",
                    "visual_check_note": "",
                    "display_sign": 1.0,
                }
            )
    return pd.DataFrame(rows)


def test_final_naming_g1_ranking_and_tags_exact() -> None:
    naming = _naming()
    evidence = pd.DataFrame(
        {
            "band": "beta",
            "component": [1, 1, 2, 2],
            "regressor": ["spd_spatial", "e_filt_spatial"] * 2,
            "t": [2.5, 4.0, 6.0, 1.0],
            "passed": [True, True, True, False],
        }
    )
    align = pd.DataFrame({"pc_band": "beta", "component": [1, 2], "q_fdr": [0.01, 0.2]})
    out = lat.finalize_naming(naming, evidence, align).set_index(["candidate_label", "component"])
    assert out.loc[("choice", 1), ["choice_a7_pass", "gate_pass", "gate_status"]].tolist() == [
        True,
        True,
        "primary",
    ]
    assert out.loc[("choice", 2), "gate_status"] == "gate_unmet"
    assert out.loc[("choice", 1), "assigning_test"] == C.ASSIGNING_TESTS["choice"]
    ev1, ev2 = out.loc[("evidence", 1)], out.loc[("evidence", 2)]
    assert [ev1["gate_rank_t"], ev2["gate_rank_t"]] == [4.0, 6.0]
    assert [ev2["gate_status"], ev2["rank_among_passers"], ev2["assigned_quoted_label"]] == [
        "primary",
        1,
        "evidence",
    ]
    assert [ev1["gate_status"], ev1["rank_among_passers"], ev1["assigned_quoted_label"]] == [
        "secondary_passer",
        2,
        "",
    ]
    assert ev1["assigning_test"] == "A5_single_regressor_cv_r2_spd+efilt"
    assert ev2["assigning_test"] == "A5_single_regressor_cv_r2_spd"
    assert out.loc[("urgency", 1), "gate_status"] == "primary"
    assert out["visual_check_status"].eq("pending").all()
    group = lat.finalize_naming(
        naming, None, align, main_evidence={"beta": 2}, matched_local={("beta", 2): 1}
    ).set_index(["candidate_label", "component"])
    assert group.loc[("evidence", 1), "assigned_quoted_label"] == "evidence"
    assert group.loc[("evidence", 2), "gate_status"] == "matched_from_main_group_only"


def test_k_cells_scaling_exact() -> None:
    scores, c_map = np.zeros((8, 12, 3, 2)), {n: i for i, n in enumerate(C.TWELVE_CONDITIONS)}
    cells = [(s, c) for s in C.TASK_CONDITION_KEYS for c in C.TRIAL_CLASSES]
    for idx, (sp, cls) in enumerate(cells, start=1):
        u_val, sep = float(idx), 1.5 * float(idx) + 0.4
        r_i, l_i = c_map[f"{sp}-{cls}-right"], c_map[f"{sp}-{cls}-left"]
        scores[:, [r_i, l_i], :, 0] = u_val
        scores[:, r_i, :, 1], scores[:, l_i, :, 1] = 0.5 * sep, -0.5 * sep
    cols = "band component replicated candidate_label gate_status display_sign".split()
    naming = pd.DataFrame(
        [("beta", 1, True, "urgency", "primary", 1.0), ("beta", 2, True, "choice", "primary", 1.0)],
        columns=cols,
    )
    counts = np.full((8, 12), 5)
    counts[0, 0] = 0
    c12 = {
        "times": np.linspace(-0.2, 0.0, 3),
        "scores": scores,
        "counts": counts,
        "names": C.TWELVE_CONDITIONS,
    }
    k_df, named = ss.compute_k_cells_scaling({"beta": c12}, naming)
    assert len(k_df) == 4
    assert list(k_df.columns) == PR_B_TABLES["k_cells_scaling.tsv"]
    assert named["mean_slope"].to_numpy() == pytest.approx([1.5], abs=1e-12)
    assert named["n_subjects"].tolist() == [7]
    naming["gate_status"] = "gate_unmet"
    all_pairs, named = ss.compute_k_cells_scaling({"beta": c12}, naming)
    pd.testing.assert_frame_equal(all_pairs, k_df)
    assert named["gate_status"].tolist() == ["gate_unmet"]


def test_config_toml_round_trip_cli_stage_and_table_schemas(tmp_path: Path) -> None:
    txt = (
        '[paths]\nbids_root = "bids"\nbehavior_root = "bids"\noutput_root = "steps"\n'
        '[analysis]\nanalysis_root = "ana"\ncells = ["dss_sloreta", "ica_lcmv"]\nshift_s = 0.1\n'
    )
    src = tmp_path / "in.toml"
    src.write_text(txt, encoding="utf-8")
    cfg = StateSpaceAnalysisConfig.from_toml(src)
    copy = tmp_path / "copy.toml"
    copy.write_text(cfg.to_toml(), encoding="utf-8")
    again = StateSpaceAnalysisConfig.from_toml(copy)
    assert again.to_dict() == cfg.to_dict()
    assert cfg.subjects_dir == cfg.state_space.bids_root.parent / "IRM"
    parsed = build_parser().parse_args(
        ["--config", str(src), "state-space", "analyze", "--stage", "pr-b"]
    )
    assert parsed.stage == "pr-b"
    assert all(len(cols) == len(set(cols)) for cols in PR_B_TABLES.values())
    assert PR_B_TABLES["frame_choice_clusters.tsv"][-1] == "onset_s"


def _toward_chosen_record(subject: str, amp: float, against: dict[tuple[str, int], int]) -> dict:
    """Trials per speed and chosen side: 3 correct, ``against`` errors with the token lead
    against the choice, 2 with it for the choice, 1 tied, and 1 ineligible trial. Component 1
    follows the choice (amp x chosen side), component 2 the evidence (amp x favoured side)."""
    rows, comp1, comp2 = [], [], []
    for speed in C.TASK_CONDITIONS:
        for side, sign in ((1, 1.0), (2, -1.0)):
            n_against = against.get((speed, side), 0)
            for kind, n, lead, dt, ev in (
                ("correct", 3, 2.0, 1000.0, sign),
                ("against", n_against, -1.0, 1500.0, -sign),
                ("for", 2, 1.0, 1200.0, sign),
                ("tied", 1, 0.0, 900.0, 0.0),
                ("ineligible", 1, -1.0, 1500.0, 100.0),
            ):
                for _ in range(n):
                    rows.append(
                        {
                            "primary_analysis_eligible": kind != "ineligible",
                            "condition": speed,
                            "trial_class_name": C.TRIAL_CLASSES[0],
                            "choice_side": side,
                            "isCorrect": kind == "correct",
                            "token_lead_at_decision_chosen": lead,
                            "dt_ms": dt,
                        }
                    )
                    comp1.append(amp * sign if kind != "ineligible" else 100.0)
                    comp2.append(amp * ev)
    times = np.round(np.linspace(-1.6, 0.6, 23), 10)
    scores = np.stack([comp1, comp2], axis=-1)[None, :, None, :] * np.ones((1, 1, times.size, 1))
    return {
        "subject": subject,
        "trials": pd.DataFrame(rows),
        "times": times,
        "scores": scores,
        "bands": ["beta"],
    }


def test_toward_chosen_errors_choice_and_evidence_components_exact() -> None:
    amps = np.array([1.0, 2.0, 3.0, 4.0, 6.0])
    two_each = {(sp, side): 2 for sp in C.TASK_CONDITIONS for side in (1, 2)}
    records = [_toward_chosen_record(f"H0{i + 1}", a, two_each) for i, a in enumerate(amps)]
    seven = {**two_each, ("Slow", 2): 1}
    one_side = {(sp, 1): 4 for sp in C.TASK_CONDITIONS}
    records += [
        _toward_chosen_record("H06", 5.0, seven),
        _toward_chosen_record("H07", 5.0, one_side),
    ]
    labels = {("beta", 1): "choice", ("beta", 2): "choice"}
    df, curves = ss.compute_toward_chosen_errors(records, {"beta": [1, 2]}, labels)
    assert list(df.columns) == PR_B_TABLES["toward_chosen_errors.tsv"]
    t1 = stats.ttest_1samp(amps, 0.0)
    rows = df.set_index(["component", "set_or_contrast"])
    against, correct = "evidence_against_choice", "correct"
    diff = f"{against}_minus_{correct}"
    assert rows["n_subjects"].tolist() == [5] * 6
    assert rows["n_subjects_excluded"].tolist() == [2] * 6
    # Choice-following: positive on errors with evidence against the choice, as on correct trials.
    assert rows.loc[(1, against), "mean"] == pytest.approx(amps.mean(), abs=1e-12)
    assert rows.loc[(1, against), "t"] == pytest.approx(t1.statistic, abs=1e-9)
    assert rows.loc[(1, correct), "mean"] == pytest.approx(amps.mean(), abs=1e-12)
    assert rows.loc[(1, diff), "mean"] == pytest.approx(0.0, abs=1e-12)
    assert np.isnan(rows.loc[(1, diff), "p"])
    # Evidence-following: negative on those errors; the difference is -2 x amplitude.
    assert rows.loc[(2, against), "mean"] == pytest.approx(-amps.mean(), abs=1e-12)
    assert rows.loc[(2, against), "t"] == pytest.approx(-t1.statistic, abs=1e-9)
    assert rows.loc[(2, diff), "mean"] == pytest.approx(-2.0 * amps.mean(), abs=1e-12)
    assert rows.loc[(2, diff), "t"] == pytest.approx(-t1.statistic, abs=1e-9)
    # Holm across the two components; the NaN p of component 1's difference is not counted.
    assert rows.loc[(1, against), "p_holm"] == pytest.approx(2.0 * t1.pvalue, abs=1e-12)
    assert rows.loc[(2, correct), "p_holm"] == pytest.approx(2.0 * t1.pvalue, abs=1e-12)
    assert rows.loc[(2, diff), "p_holm"] == pytest.approx(t1.pvalue, abs=1e-12)
    assert rows.loc[(1, against), "median_dt_s"] == pytest.approx(1.5)
    assert rows.loc[(1, correct), "median_dt_s"] == pytest.approx(1.0)
    assert np.isnan(rows.loc[(1, diff), "median_dt_s"])
    h5_cols = PR_B_TABLES["toward_chosen_error_curves.h5"]
    for comp, sign in ((1, 1.0), (2, -1.0)):
        grp = curves[f"beta/pc{comp}"]
        assert sorted(grp) == sorted(h5_cols)
        assert grp["subjects"].tolist() == [f"H0{i + 1}".encode() for i in range(5)]
        assert grp["times"] == pytest.approx(np.round(np.linspace(-1.5, 0.5, 21), 10))
        assert grp[f"curve_{against}"] == pytest.approx(sign * amps[:, None] * np.ones((5, 21)))
        assert grp[f"window_{against}"] == pytest.approx(sign * amps)
        assert grp["curve_evidence_for_choice"] == pytest.approx(amps[:, None] * np.ones((5, 21)))
        assert grp[f"n_trials_{against}"].tolist() == [8] * 5
        assert grp["median_dt_s_evidence_for_choice"] == pytest.approx([1.2] * 5)
    one, _ = ss.compute_toward_chosen_errors(records, {"beta": [2]}, labels)
    np.testing.assert_allclose(one["p_holm"], one["p"])
    none, none_curves = ss.compute_toward_chosen_errors(records, {"beta": []}, labels)
    assert none.empty and list(none.columns) == PR_B_TABLES["toward_chosen_errors.tsv"]
    assert none_curves == {}


def _class_path_inputs(n_comp: int = 3) -> tuple[dict[str, object], list[pd.DataFrame]]:
    """Four participants, 12 classes on a 0.01 s grid; press 0.2 s after estimated commitment.

    Class decision times average 814, 1114 and 1314 ms (easy, ambiguous, misleading), so the first
    tokens lie at -0.6, -0.9 and -1.1 s. PC1 is 1 x (p + 1) x t in Fast and 3 x (p + 1) x t in Slow;
    PC2 is (class index + 1) x t; PC3 is -3 t on right choices and +t on left choices. Participant
    4 has no Slow easy-left trials.
    """
    times = np.round(np.arange(-200, 101) * 0.01, 10)
    scores = np.zeros((4, 12, times.size, n_comp))
    counts = np.full((4, 12), 5)
    dt_by_class = {"easy": 814.0, "ambiguous": 1114.0, "misleading": 1314.0}
    cols = "primary_analysis_eligible condition trial_class_name choice_side dt_ms"
    rows: list[list[tuple[object, ...]]] = [
        [(False, "Fast", "easy", 1, 9000.0, 200.0)] for _ in range(4)
    ]
    for i, name in enumerate(C.TWELVE_CONDITIONS):
        speed, cls, side = name.split("-")
        c6 = C.SIX_CONDITIONS.index(f"{cls}-{side}")
        cell_dt = dt_by_class[cls] + (-100.0 if speed == "fast" else 100.0)
        for p in range(4):
            if (p, name) == (3, "slow-easy-left"):
                counts[p, i], scores[p, i] = 0, np.nan
                continue
            scores[p, i, :, 0] = (1.0 if speed == "fast" else 3.0) * (p + 1) * times
            scores[p, i, :, 1] = (c6 + 1) * times
            scores[p, i, :, 2] = (-3.0 if side == "right" else 1.0) * times
            rows[p].extend(
                (True, C.CONDITION_BY_KEY[speed], cls, C.SIDE_CODE_BY_LABEL[side], dt, 200.0)
                for dt in (cell_dt - 50.0, cell_dt + 50.0)
            )
    view = {"times": times, "scores": scores, "names": list(C.TWELVE_CONDITIONS), "counts": counts}
    return view, [pd.DataFrame(r, columns=[*cols.split(), "motor_baseline_ms"]) for r in rows]


def _path_naming(rows: list[tuple[str, int, bool, str, str, float]]) -> pd.DataFrame:
    cols = "band component replicated candidate_label gate_status display_sign"
    return pd.DataFrame(rows, columns=cols.split())


def _path_clusters(rows: list[tuple[object, ...]]) -> pd.DataFrame:
    cols = "band component contrast t_start_s t_end_s p_cluster q_fdr"
    return pd.DataFrame(rows, columns=cols.split())


def test_class_paths_3d_pooling_origin_and_first_tokens_exact() -> None:
    view, trials = _class_path_inputs()
    naming = _path_naming(
        [
            ("beta", 1, True, "urgency", "primary", 1.0),
            ("beta", 2, True, "evidence", "gate_unmet", 1.0),
            ("beta", 3, True, "choice", "primary", -1.0),
        ]
    )
    clusters = _path_clusters(
        [
            ("beta", 2, "right_minus_left", -0.5, -0.3, 0.01, 0.02),
            ("beta", 2, "fast_minus_slow", -0.4, -0.2, 0.01, 0.02),
            ("beta", 2, "right_minus_left", 0.1, 0.6, 0.01, 0.02),
            ("beta", 2, "right_minus_left", -0.9, -0.7, 0.01, 0.2),
            ("beta", 2, "easy_minus_misleading", -1.0, -0.8, 0.001, 0.001),
            ("beta", 2, "fast_minus_slow", np.nan, np.nan, np.nan, 1.0),
        ]
    )
    ds, axes = ss.build_class_paths_3d("dss_sloreta", {"beta": view}, trials, naming, clusters)
    assert list(axes.columns) == PR_B_TABLES["class_paths_3d_axes.tsv"]
    assert set(ds["beta"]) == set(PR_B_TABLES["class_paths_3d.h5"])
    # Union of the significant Right - Left and Fast - Slow clusters inside [-1.1, 0.2] s:
    # [-0.5, -0.2] and [0.1, 0.2].
    row = axes.iloc[0]
    assert row[["band", "urgency_component", "choice_component", "third_component"]].tolist() == [
        "beta",
        1,
        3,
        2,
    ]
    got = row[["third_cluster_time_s", "window_start_s", "window_end_s"]].to_numpy(dtype=float)
    assert got == pytest.approx([0.4, -1.1, 0.2], abs=1e-9)
    b = ds["beta"]
    assert b["components"].tolist() == [1, 3, 2]
    assert b["n_subjects"].tolist() == [4, 3, 4, 4, 4, 4]
    first = [-0.6, -0.6, -0.9, -0.9, -1.1, -1.1]
    assert b["t_first_token_s"] == pytest.approx(first, abs=1e-9)
    assert b["t_press_s"] == pytest.approx([0.2] * 6, abs=1e-9)
    # Slopes after pooling: PC1 the mean over participants of 2 (p + 1) (5; 4 without
    # participant 4); PC3 signed and centred on the mean of the two sides: 2 and -2; PC2 class + 1.
    slopes = np.array(
        [[5.0, 4.0, 5.0, 5.0, 5.0, 5.0], [2.0, -2.0] * 3, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]]
    ).T
    times = view["times"]
    for c_i, t0 in enumerate(first):
        on = (times > t0 - 1e-9) & (times < 0.2 + 1e-9)
        path = b["paths"][c_i]
        assert np.isfinite(path[:, 0]).tolist() == on.tolist()
        assert path[on][0].tolist() == [0.0, 0.0, 0.0]
        want = (times[on] - times[on][0])[:, None] * slopes[c_i]
        np.testing.assert_allclose(path[on], want, atol=1e-9)


def test_class_paths_3d_third_axis_rule_ties_and_named_bands_exact() -> None:
    view, trials = _class_path_inputs(n_comp=6)
    beta = [
        ("beta", 1, True, "urgency", "primary", 1.0),
        ("beta", 2, True, "choice", "primary", 1.0),
        *(("beta", c, True, "urgency", "gate_unmet", 1.0) for c in (3, 4, 5)),
        ("beta", 6, False, "urgency", "gate_unmet", 1.0),
    ]
    others = [
        ("alpha", 1, True, "urgency", "primary", 1.0),
        ("alpha", 2, True, "choice", "gate_unmet", 1.0),
        ("alpha", 3, True, "urgency", "gate_unmet", 1.0),
        ("theta", 1, True, "urgency", "primary", 1.0),
        ("theta", 1, True, "choice", "primary", 1.0),
        ("theta", 2, True, "urgency", "gate_unmet", 1.0),
    ]
    clusters = _path_clusters(
        [
            ("beta", 1, "right_minus_left", -1.0, 0.0, 0.001, 0.001),
            ("beta", 3, "right_minus_left", -0.5, -0.3, 0.01, 0.02),
            ("beta", 4, "fast_minus_slow", -0.6, -0.3, 0.01, 0.02),
            ("beta", 5, "right_minus_left", -0.3, 0.0, 0.01, 0.02),
            ("beta", 6, "right_minus_left", -1.0, 0.0, 0.001, 0.001),
        ]
    )
    bands = {b: view for b in ("beta", "alpha", "theta")}
    ds, axes = ss.build_class_paths_3d(
        "dss_sloreta", bands, trials, _path_naming(beta + others), clusters
    )
    # PC4 and PC5 tie at 0.3 s; the lower number wins. Alpha has no "choice"; in theta
    # "urgency" and "choice" are the same component.
    assert list(ds) == ["beta"] and axes["band"].tolist() == ["beta"]
    assert axes[["third_component", "third_cluster_time_s"]].iloc[0].tolist() == pytest.approx(
        [4, 0.3], abs=1e-9
    )
    no_choice = [r if r[3] != "choice" else (*r[:4], "gate_unmet", 1.0) for r in beta]
    ds0, axes0 = ss.build_class_paths_3d(
        "dss_sloreta", {"beta": view}, trials, _path_naming(no_choice), clusters
    )
    assert ds0 == {} and axes0.empty
    assert list(axes0.columns) == PR_B_TABLES["class_paths_3d_axes.tsv"]


def _choice_commit_records(n_sub: int = 8) -> list[dict[str, object]]:
    """Records for the commitment regression; every score has opposite signs on the two sides.

    Each block x trial class has four decision times, each with one right and one left trial.
    Right choice = +1, left = -1 (``side``). Before estimated commitment: PC1 = side (2 + 0.1 s),
    a constant toward-chosen level; PC2 = side (0.3 + g log(dt)), g = 1.5 + 0.1 s; PC3 = side
    (-0.2 + h log(dt)), h = 0.5 + 0.2 (s mod 3), for participant s = 0, 1, ... Before the press
    the log(dt) terms are absent.
    """
    t_dec, t_go = np.array([-0.4, -0.2, 0.0]), np.array([-0.5, -0.35, -0.2])
    out = []
    for s_i in range(n_sub):
        rows = [
            (sp, cls, side, base + 600.0 * sp_i + 20.0 * c_i + 10.0 * s_i)
            for sp_i, sp in enumerate(C.TASK_CONDITIONS)
            for c_i, cls in enumerate(C.TRIAL_CLASSES)
            for base in (600.0, 800.0, 1000.0, 1200.0)
            for side in (1, 2)
        ]
        tr = pd.DataFrame(rows, columns=["condition", "trial_class_name", "choice_side", "dt_ms"])
        tr.insert(0, "trial_id", [f"t{i}" for i in range(len(tr))])
        tr.insert(1, "primary_analysis_eligible", True)
        side = np.where(tr["choice_side"].eq(1), 1.0, -1.0)
        log_dt = np.log(tr["dt_ms"].to_numpy() / 1000.0)
        g, h = 1.5 + 0.1 * s_i, 0.5 + 0.2 * (s_i % 3)
        commit = side[:, None] * np.stack(
            [np.full(log_dt.shape, 2.0 + 0.1 * s_i), 0.3 + g * log_dt, -0.2 + h * log_dt], axis=1
        )
        press = side[:, None] * np.array([2.0 + 0.1 * s_i, 0.3, -0.2])
        n_tr, ids = len(tr), tr["trial_id"].tolist()
        out.append(
            dict(
                subject=f"H{s_i + 1:02d}",
                bands=["beta"],
                decision_trials=tr,
                decision_times=t_dec,
                decision_scores=np.repeat(commit[None, :, None, :], t_dec.size, axis=2),
                go_trials=tr,
                go_times=t_go,
                go_scores=np.zeros((1, n_tr, t_go.size, 3)),
                go_trial_ids=ids,
                enter_trials=tr,
                enter_times=t_dec,
                enter_scores=np.repeat(press[None, :, None, :], t_dec.size, axis=2),
            )
        )
    return out


def test_choice_toward_chosen_slopes_where_the_signed_score_cancels_exact() -> None:
    labels = {("beta", c): "choice" for c in (1, 2, 3)}

    def run(named: list[int], **kw: object) -> tuple[pd.DataFrame, ...]:
        return ss.compute_commitment_dt_regression(
            "dss_sloreta", _choice_commit_records(), {"beta": named}, labels, n_resamples=50, **kw
        )

    reg, slopes, fifths = run([1, 2], toward_chosen=True)
    names = ("toward_chosen_commit_vs_dt", "toward_chosen_commit_vs_dt_slopes")
    assert list(reg.columns) == PR_B_TABLES[f"{names[0]}.tsv"]
    assert list(slopes.columns) == PR_B_TABLES[f"{names[1]}.tsv"]
    assert list(fifths.columns) == PR_B_TABLES["toward_chosen_commit_dt_fifths.tsv"]
    assert set(reg["outcome"]) == {"commit_level", "press_level", "commit_minus_press"}
    g = 1.5 + 0.1 * np.arange(8)
    all_sc = slopes.query("speed_scope == 'all'")
    commit = all_sc.query("outcome == 'commit_level'").pivot(
        index="subject", columns="component", values="beta_log_dt"
    )
    # Constant toward-chosen level: slope 0; level growing with decision time: slope g.
    np.testing.assert_allclose(commit[1], 0.0, atol=1e-9)
    np.testing.assert_allclose(commit[2], g, atol=1e-9)
    press = all_sc.query("outcome == 'press_level'")["beta_log_dt"].to_numpy()
    np.testing.assert_allclose(press, 0.0, atol=1e-9)
    row = reg.query("component == 2 and speed_scope == 'all'").set_index("outcome")
    t_ref = stats.ttest_1samp(g, 0.0)
    got = row.loc["commit_level", ["mean_beta_log_dt", "t", "p"]].to_numpy(dtype=float)
    assert got == pytest.approx([g.mean(), t_ref.statistic, t_ref.pvalue], rel=1e-9)
    assert row.loc["commit_minus_press", "mean_beta_log_dt"] == pytest.approx(g.mean(), rel=1e-9)
    # Fifths within each block: 8 participants x 2 blocks x 5 fifths per component; the
    # constant component sits at 2 + 0.1 s in every fifth.
    pc1 = fifths.query("component == 1")
    assert len(pc1) == 80 and pc1["n_trials"].sum() == 8 * 48
    level = 2.0 + 0.1 * pc1["subject"].str[1:].astype(int).sub(1)
    np.testing.assert_allclose(pc1["mean_score"], level, atol=1e-9)
    # The signed score pooled over right and left choices cancels for the growing component.
    _, signed, _ = run([2])
    signed_commit = signed.query("outcome == 'commit_level' and speed_scope == 'all'")
    np.testing.assert_allclose(signed_commit["beta_log_dt"], 0.0, atol=1e-9)
    # Holm across the components named "choice": none, one, two.
    none = run([], toward_chosen=True)
    assert all(frame.empty for frame in none)
    assert list(none[0].columns) == PR_B_TABLES[f"{names[0]}.tsv"]
    one = run([2], toward_chosen=True)[0]
    np.testing.assert_allclose(one["p_holm"], one["p"])
    two = run([2, 3], toward_chosen=True)[0].query("speed_scope == 'all'")
    for outcome in ("commit_level", "commit_minus_press"):
        grp = two.query("outcome == @outcome")
        want = multipletests(grp["p"].to_numpy(), method="holm")[1]
        np.testing.assert_allclose(grp["p_holm"].to_numpy(), want)
