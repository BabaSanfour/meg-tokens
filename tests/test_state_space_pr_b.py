"""Exact-number synthetic tests for PR-B: A5 evidence regressors, A7 frames, final naming."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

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
