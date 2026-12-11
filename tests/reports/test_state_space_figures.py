"""Every state-space figure is drawn from the synthetic participants of the statistics tests."""

from __future__ import annotations

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from meg_tokens.core import constants as C
from meg_tokens.io import StateSpaceAnalysisLayout, StateSpaceLayout, save_table
from meg_tokens.workflows.state_space import _write_h5
from state_space import render_figures
from tests.test_state_space_analysis import analysis_tables, regional_tables


def test_every_figure_is_drawn(tmp_path: Path) -> None:
    steps_root, analysis_root = tmp_path / "steps", tmp_path / "analysis"
    steps, layout = StateSpaceLayout(steps_root), StateSpaceAnalysisLayout(analysis_root)
    q_names = [f"{sp}-q{k}" for sp in ("fast", "slow") for k in range(1, C.QUINTILE_COUNT + 1)]
    proj = dict(
        times=np.linspace(-0.5, 0.5, 11),
        fit_scores=np.ones((4, 4, 11, 3)),
        class12_scores=np.ones((4, 12, 11, 3)),
        class12_names=np.array(C.TWELVE_CONDITIONS, "S"),
        err_ch_scores=np.ones((4, 4, 11, 3)),
        err_ch_names=np.array(list(C.ERROR_CHOSEN_SIDE_QUERIES), "S"),
        quintile_scores=np.ones((4, 10, 11, 3)),
        quintile_names=np.array(q_names, "S"),
        quintile_dt_ms=np.tile(np.linspace(600.0, 1400.0, 5), (4, 2)),
    )
    groups = {f"projections/{lk}": proj for lk in ("decision", *C.QUINTILE_LOCKS)}
    groups["fit_groups"] = np.array(list(C.FIT_GROUP_QUERIES), "S")
    for band in ("beta", C.BAND_NAMES[0]):
        _write_h5(steps.pca_band(band=band), groups, {"band": band})
    g_t, g_st = np.linspace(-0.5, 0.2, 8), np.linspace(-0.45, 0.15, 7)
    g_h5 = {
        "subjects": np.array(["H01", "H02", "H03", "H04"], "S"),
        "groups": np.array(list(C.FIT_GROUP_QUERIES), "S"),
        "times": g_t,
        "speed_times": g_st,
        "condition_metrics/top4/speed_timecourse_sigma25ms": np.ones((4, 4, g_st.size)),
        "pair_metrics/top4/fast_vs_slow/cv_separation_sq": np.ones((4, g_t.size)),
        "pair_metrics/top4/right_vs_left/cv_separation_sq": np.full((4, g_t.size), 0.5),
    }
    _write_h5(steps.geometry_band(band="beta"), g_h5, {"band": "beta"})
    save_table(steps.trial_summary(), pd.DataFrame({"subject": ["H01"], "lock": "decision"}))
    trials = steps.trial_table(subject="H01", lock="decision")
    save_table(trials, pd.DataFrame({"motor_baseline_ms": [450.0]}))
    split_half = {"split_half": {"abs_cosines": np.full((6, 3), 0.92)}}
    cols = "band component participation_ratio split_half_median_abs_cos split_half_pass".split()
    s_rows = [(b, c, 2.5, 0.92, c < 3) for b in C.BAND_NAMES for c in (1, 2, 3)]
    summary = pd.DataFrame(s_rows, columns=cols)
    for cell in C.FULL_STATE_SPACE_CELLS:
        cell_steps = layout.steps_layout(cell, base_steps_root=steps_root)
        exp = steps_root if cell == "dss_sloreta" else steps_root / "robustness" / cell
        assert cell_steps.output_root == exp and cell_steps.config_copy() == exp / "config.toml"
        cell_steps.pca_summary().parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(cell_steps.pca_summary(), sep="\t", index=False)
        for band in C.BAND_NAMES:
            _write_h5(cell_steps.pca_replication(band=band), split_half, {"band": band})
    for path, val in {**analysis_tables(), **regional_tables()}.items():
        if path.startswith("_"):
            continue
        if isinstance(val, pd.DataFrame):
            save_table(layout.table(*f"{path}.tsv".split("/")), val)
        else:
            _write_h5(layout.table(*path.split("/")), val, {"cell": "dss_sloreta"})
    lks, hm = ("decision", "enter"), ("contra", "ipsi")
    vis = ("evidence_window", "leading_timevarying", "token_by_token")
    rois = [("beta", "choice", r) for r in C.MOTOR_BETA_ROIS] + [
        ("alpha", f, "visual") for f in vis
    ]
    r_grid, m_grid = list(product(rois, lks)), list(product(C.MOTOR_BETA_ROIS, hm, lks))
    regs = ("e_filt_spatial", "spd_spatial")
    maps_u = (("unflipped", "L_4_ROI-lh"), *((m, "4") for m in (*hm, "contra_minus_ipsi")))
    ev_checks = (
        ("e_filt_at_commit", "spd_at_commit"),
        ("e_filt_at_commit", "e_logodds_at_commit"),
        ("e_filt_unit_gain", "spd_pooled"),
    )
    roi_tail = ("balanced_vs_zero", -0.4, 0.0, 0.01, 0.01, 0.8, 0.02)
    extra = {
        "evidence_regressors/single_regressor_decile_profiles": (
            "band component regressor mean_regressor_val mean_score",
            [("beta", c, r, d - 1.0, d) for c, r, d in product((1, 2, 3), regs, (0.0, 1.0))],
        ),
        "evidence_regressors/cv_r2_comparison": (
            "band target target_type window model_a model_b mean_delta_r2 ci95_low ci95_high q_fdr",
            [
                ("beta", tgt, tt, w, a, b, 0.5, 0.3, 0.7, 0.01)
                for (tgt, tt), w, (a, b) in product(
                    (("PC3", "component"), ("visual", "roi")),
                    (C.EVIDENCE_MAIN_WINDOW, C.EVIDENCE_LEVEL_WINDOW),
                    (*C.EVIDENCE_CONTRASTS, *ev_checks),
                )
            ],
        ),
        "evidence_regressors/collinearity_vif": (
            "condition trial_class lag_ms mean_vif_efilt",
            [(s, c, lg, 1.5) for s, c, lg in product(C.TASK_CONDITIONS, C.TRIAL_CLASSES, (0, 50))],
        ),
        "evidence_regressors/regional_180pair_clusters": (
            "band model_contrast p_cluster q_fdr pairs mean_delta_r2",
            [("beta", f"{a}_vs_{b}", 0.01, 0.01, "4", 0.1) for a, b in C.EVIDENCE_CONTRASTS],
        ),
        "lateralization/planned_roi_curves": (
            "band frame roi_group lock time_s mean_diff_db ci95_low ci95_high",
            [(*sp, lk, t, -0.5, -0.7, -0.3) for (sp, lk), t in product(r_grid, (-0.5, 0.5))],
        ),
        "lateralization/planned_roi_summary": (
            "band frame roi_group lock contrast t_start_s t_end_s p_cluster q_fdr "
            "half_peak_dt_spearman_r half_peak_dt_p",
            [(*sp, lk, *roi_tail) for sp, lk in r_grid],
        ),
        "lateralization/planned_roi_half_peak_subjects": (
            "band frame roi_group lock subject mean_dt_s half_peak_s",
            [
                (*sp, lk, s, d, -0.3)
                for (sp, lk), (s, d) in product(r_grid, (("H01", 0.6), ("H02", 0.9)))
            ],
        ),
        "lateralization/frame_choice_clusters": (
            "band lock contrast p_cluster q_fdr pairs mean_diff_db",
            [("beta", "enter", "balanced_vs_zero", 0.01, 0.01, "4", -1.5)],
        ),
        "lateralization/commit_power_vs_dt_quintiles": (
            "band roi_group hemisphere_measure lock speed quintile mean_dt_s mean_value "
            "within_ci95_half",
            [
                ("beta", *k, "pooled", q, d, -1.0, 0.1)
                for k, (q, d) in product(m_grid, ((1, 0.7), (2, 1.1)))
            ],
        ),
        "lateralization/commit_power_vs_dt_rois": (
            "band roi_group hemisphere_measure lock mean_slope ci95_low ci95_high q_fdr",
            [("beta", *k, -0.5, -0.8, -0.2, 0.01) for k in m_grid],
        ),
        "lateralization/commit_power_vs_dt_maps": (
            "band lock hemisphere_measure unit_name mean_slope cluster_p cluster_q_fdr",
            [("beta", lk, m, u, -0.5, 0.01, 0.01) for lk, (m, u) in product(lks, maps_u)],
        ),
    }
    for path, (cols_s, rows) in extra.items():
        df = pd.DataFrame(rows, columns=cols_s.split())
        save_table(layout.table(*f"{path}.tsv".split("/")), df)
    rr_lh = np.array([[-2.0, 0, 0], [-1.0, 1, 0], [-1.0, 0, 1], [-2.0, 1, 1]])
    tris, sulc = np.array([[0, 1, 2], [1, 2, 3]], np.int32), np.array([1.0, 1, -1, -1])
    lh = (rr_lh, tris, np.array([0, 0, 0, 1], np.int32), sulc)
    rh = (rr_lh + [3.0, 0, 0], tris, np.array([2, 2, 2, 3], np.int32), sulc)

    written = render_figures(analysis_root, steps_root, surfaces=(lh, rh))

    expected = (
        "components loading_maps timecourses fifths_go fifths_press urgency_fast_slow "
        "urgency_checks separation_vs_level class_paths_3d "
        "filtered_evidence_vs_success_probability motor_choice_lateralization "
        "motor_beta_commit_vs_dt choice_commit_vs_dt secondary_passers visual_check_sheet "
        "toward_chosen_errors evidence_lag_profiles visual_stimulus_lateralization "
        "lateralization_half_peak_vs_dt chosen_hand_lateralization_maps commit_power_vs_dt_maps "
        "trajectory_speed trajectory_separation trajectory_turn_times "
        "tonic_baseline_maps tonic_baseline_summary feedback_components "
        "feedback_regional_maps feedback_planned_rois prepress_dt_regional "
        "decisive_token_slow_errors"
    )
    assert {p.stem for p in written if p.suffix == ".pdf"} == set(expected.split())
    assert any(p.name == "visual_check_sheet.tsv" for p in written)
    assert all(p.is_file() for p in written)
