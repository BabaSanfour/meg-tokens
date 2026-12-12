"""Every state-space figure is drawn from the synthetic participants of the statistics tests."""

from __future__ import annotations

from itertools import product
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from meg_tokens.core import constants as C
from meg_tokens.io import (
    StateSpaceAnalysisLayout,
    StateSpaceLayout,
    load_table,
    save_table,
    write_h5,
)
from state_space import render_figures
import state_space_regional as reg_fig
from tests.test_state_space_analysis import SOURCES, analysis_tables, regional_tables


EXPECTED_PDF_STEMS = {
    "components",
    "loading_maps",
    "timecourses",
    "fifths_go",
    "fifths_press",
    "urgency_fast_slow",
    "urgency_checks",
    "separation_vs_level",
    "class_paths_3d",
    "evidence_slope_timecourses",
    "filtered_evidence_vs_success_probability",
    "motor_choice_lateralization",
    "motor_beta_commit_vs_dt",
    "choice_commit_vs_dt",
    "secondary_passers",
    "visual_check_sheet",
    "toward_chosen_errors",
    "evidence_lag_profiles",
    "visual_stimulus_lateralization",
    "lateralization_half_peak_vs_dt",
    "chosen_hand_lateralization_maps",
    "commit_power_vs_dt_maps",
    "trajectory_speed",
    "trajectory_separation",
    "trajectory_turn_times",
    "tonic_baseline_maps",
    "tonic_baseline_summary",
    "feedback_components",
    "feedback_regional_maps",
    "feedback_planned_rois",
    "prepress_dt_regional",
    "decisive_token_slow_errors",
    "motor_visual_token_kernels",
    "wholecortex_kernel_drop",
    "sentinel_token_kernels",
    "choice_evidence_tests",
    "commitment_timing_scatter",
    "wholecortex_timing_slopes",
    "post_error_pretrial",
    "previous_hand_carryover",
    "responder_associations",
    "pretrial_responder_maps",
}


def _write_synthetic_steps(
    steps: StateSpaceLayout, layout: StateSpaceAnalysisLayout, steps_root: Path
) -> None:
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
        write_h5(steps.pca_band(band=band), groups, {"band": band})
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
    write_h5(steps.geometry_band(band="beta"), g_h5, {"band": "beta"})
    save_table(steps.trial_summary(), pd.DataFrame({"subject": ["H01"], "lock": "decision"}))
    save_table(
        steps.trial_table(subject="H01", lock="decision"),
        pd.DataFrame({"motor_baseline_ms": [450.0]}),
    )
    split_half = {"split_half": {"abs_cosines": np.full((6, 3), 0.92)}}
    cols = [
        "band",
        "component",
        "participation_ratio",
        "split_half_median_abs_cos",
        "split_half_pass",
    ]
    s_rows = [(b, c, 2.5, 0.92, c < 3) for b in C.BAND_NAMES for c in (1, 2, 3)]
    summary = pd.DataFrame(s_rows, columns=cols)
    for cell in C.FULL_STATE_SPACE_CELLS:
        cell_steps = layout.steps_layout(cell, base_steps_root=steps_root)
        exp = steps_root if cell == "dss_sloreta" else steps_root / "robustness" / cell
        assert cell_steps.output_root == exp and cell_steps.config_copy() == exp / "config.toml"
        cell_steps.pca_summary().parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(cell_steps.pca_summary(), sep="\t", index=False)
        for band in C.BAND_NAMES:
            write_h5(cell_steps.pca_replication(band=band), split_half, {"band": band})


def _write_evidence_figure_tables(layout: StateSpaceAnalysisLayout) -> None:
    regs = ("e_filt_spatial", "spd_spatial")
    ev_checks = (
        ("e_filt_at_commit", "spd_at_commit"),
        ("e_filt_at_commit", "e_logodds_at_commit"),
        ("e_filt_unit_gain", "spd_pooled"),
    )
    tables = {
        "single_regressor_decile_profiles.tsv": (
            [
                "band",
                "component",
                "regressor",
                "choice_side",
                "decile_idx",
                "mean_regressor_val",
                "mean_score",
            ],
            [
                ("beta", c, r, sd, idx + 1, d - 1.0, d)
                for c, r, sd, (idx, d) in product(
                    (1, 2, 3), regs, C.SIDE_LABELS, enumerate((0.0, 1.0))
                )
            ],
        ),
        "cv_r2_comparison.tsv": (
            [
                "band",
                "target",
                "target_type",
                "window",
                "model_a",
                "model_b",
                "mean_delta_r2",
                "ci95_low",
                "ci95_high",
                "q_fdr",
            ],
            [
                ("beta", tgt, tt, w, a, b, 0.5, 0.3, 0.7, 0.01)
                for (tgt, tt), w, (a, b) in product(
                    (("PC3", "component"), ("visual", "roi")),
                    (C.EVIDENCE_MAIN_WINDOW, C.EVIDENCE_LEVEL_WINDOW),
                    (*C.EVIDENCE_CONTRASTS, *ev_checks),
                )
            ],
        ),
        "collinearity_vif.tsv": (
            ["condition", "trial_class", "lag_ms", "mean_vif_efilt"],
            [(s, c, lg, 1.5) for s, c, lg in product(C.TASK_CONDITIONS, C.TRIAL_CLASSES, (0, 50))],
        ),
    }
    for filename, (cols, rows) in tables.items():
        save_table(layout.table("evidence_regressors", filename), pd.DataFrame(rows, columns=cols))


_LAT_BASE = ("band", "frame", "roi_group", "lock")
_DT_BASE = ("band", "roi_group", "hemisphere_measure", "lock")


def _write_lateralization_figure_tables(layout: StateSpaceAnalysisLayout) -> None:
    lks = ("decision", "enter")
    vis = ("evidence_window", "leading_timevarying", "token_by_token")
    rois = [("beta", "choice", r) for r in C.MOTOR_BETA_ROIS] + [
        ("alpha", f, "visual") for f in vis
    ]
    r_grid = list(product(rois, lks))
    roi_tail = ("balanced_vs_zero", -0.4, 0.0, 0.01, 0.01, 0.8, 0.02)
    tables = {
        "planned_roi_curves.tsv": (
            [*_LAT_BASE, "time_s", "mean_diff_db", "ci95_low", "ci95_high"],
            [(*sp, lk, t, -0.5, -0.7, -0.3) for (sp, lk), t in product(r_grid, (-0.5, 0.5))],
        ),
        "planned_roi_summary.tsv": (
            [
                *_LAT_BASE,
                "contrast",
                "t_start_s",
                "t_end_s",
                "p_cluster",
                "q_fdr",
                "half_peak_dt_spearman_r",
                "half_peak_dt_p",
            ],
            [(*sp, lk, *roi_tail) for sp, lk in r_grid],
        ),
        "planned_roi_half_peak_subjects.tsv": (
            [*_LAT_BASE, "subject", "mean_dt_s", "half_peak_s"],
            [
                (*sp, lk, s, d, -0.3)
                for (sp, lk), (s, d) in product(r_grid, (("H01", 0.6), ("H02", 0.9)))
            ],
        ),
        "frame_choice_clusters.tsv": (
            ["band", "lock", "contrast", "p_cluster", "q_fdr", "pairs", "mean_diff_db"],
            [("beta", "enter", "balanced_vs_zero", 0.01, 0.01, "4", -1.5)],
        ),
    }
    for filename, (cols, rows) in tables.items():
        save_table(layout.table("lateralization", filename), pd.DataFrame(rows, columns=cols))


def _write_commit_dt_figure_tables(layout: StateSpaceAnalysisLayout) -> None:
    lks, hm = ("decision", "enter"), ("contra", "ipsi")
    m_grid = list(product(C.MOTOR_BETA_ROIS, hm, lks))
    maps_u = (("unflipped", "L_4_ROI-lh"), *((m, "4") for m in (*hm, "contra_minus_ipsi")))
    tables = {
        "commit_power_vs_dt_quintiles.tsv": (
            [*_DT_BASE, "speed", "quintile", "mean_dt_s", "mean_value", "within_ci95_half"],
            [
                ("beta", *k, "pooled", q, d, -1.0, 0.1)
                for k, (q, d) in product(m_grid, ((1, 0.7), (2, 1.1)))
            ],
        ),
        "commit_power_vs_dt_rois.tsv": (
            [*_DT_BASE, "mean_slope", "ci95_low", "ci95_high", "q_fdr"],
            [("beta", *k, -0.5, -0.8, -0.2, 0.01) for k in m_grid],
        ),
        "commit_power_vs_dt_maps.tsv": (
            [
                "band",
                "lock",
                "hemisphere_measure",
                "unit_name",
                "mean_slope",
                "cluster_p",
                "cluster_q_fdr",
            ],
            [("beta", lk, m, u, -0.5, 0.01, 0.01) for lk, (m, u) in product(lks, maps_u)],
        ),
    }
    for filename, (cols, rows) in tables.items():
        save_table(layout.table("lateralization", filename), pd.DataFrame(rows, columns=cols))


def test_every_figure_is_drawn(tmp_path: Path) -> None:
    steps_root, analysis_root = tmp_path / "steps", tmp_path / "analysis"
    steps, layout = StateSpaceLayout(steps_root), StateSpaceAnalysisLayout(analysis_root)
    _write_synthetic_steps(steps, layout, steps_root)
    for path, val in {**analysis_tables(), **regional_tables()}.items():
        if path.startswith("_") or (isinstance(val, pd.DataFrame) and val.empty):
            continue
        if isinstance(val, pd.DataFrame):
            save_table(layout.table(*f"{path}.tsv".split("/")), val)
        else:
            write_h5(layout.table(*path.split("/")), val, {"cell": "dss_sloreta"})
    _write_evidence_figure_tables(layout)
    _write_lateralization_figure_tables(layout)
    _write_commit_dt_figure_tables(layout)
    rr_lh = np.array([[-2.0, 0, 0], [-1.0, 1, 0], [-1.0, 0, 1], [-2.0, 1, 1]])
    tris, sulc = np.array([[0, 1, 2], [1, 2, 3]], np.int32), np.array([1.0, 1, -1, -1])
    lh = (rr_lh, tris, np.array([0, 0, 0, 1], np.int32), sulc)
    rh = (rr_lh + [3.0, 0, 0], tris, np.array([2, 2, 2, 3], np.int32), sulc)

    written = render_figures(analysis_root, steps_root, surfaces=(lh, rh))

    assert {p.stem for p in written if p.suffix == ".pdf"} == EXPECTED_PDF_STEMS
    assert any(p.name == "visual_check_sheet.tsv" for p in written)
    assert all(p.is_file() for p in written)


def test_prd_figures_draw_without_warnings(tmp_path: Path) -> None:
    analysis_root = tmp_path / "analysis"
    layout = StateSpaceAnalysisLayout(analysis_root)
    for path, val in {**analysis_tables(), **regional_tables()}.items():
        if path.startswith("_") or (isinstance(val, pd.DataFrame) and val.empty):
            continue
        if isinstance(val, pd.DataFrame):
            save_table(layout.table(*f"{path}.tsv".split("/")), val)
    naming = load_table(layout.table("components", "naming_criteria.tsv"))
    rr_lh = np.array([[-2.0, 0, 0], [-1.0, 1, 0], [-1.0, 0, 1], [-2.0, 1, 1]])
    tris = np.array([[0, 1, 2], [1, 2, 3]], np.int32)
    sulc = np.array([1.0, 1, -1, -1])
    lh = (rr_lh, tris, np.array([0, 0, 0, 1], np.int32), sulc)
    rh = (rr_lh + [3.0, 0, 0], tris, np.array([2, 2, 2, 3], np.int32), sulc)
    surfaces = (lh, rh)
    out = tmp_path / "figures"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        written = [
            *reg_fig.motor_visual_token_kernels_figure(layout, out),
            *reg_fig.wholecortex_kernel_drop_figure(layout, out, surfaces, SOURCES["beta"]),
            *reg_fig.sentinel_token_kernels_figure(layout, out),
            *reg_fig.choice_evidence_tests_figure(layout, naming, out),
            *reg_fig.commitment_timing_scatter_figure(layout, out),
            *reg_fig.wholecortex_timing_slopes_figure(layout, out, surfaces, SOURCES["beta"]),
        ]
    stems = {p.stem for p in written if p.suffix == ".pdf"}
    assert stems == {
        "motor_visual_token_kernels",
        "wholecortex_kernel_drop",
        "sentinel_token_kernels",
        "choice_evidence_tests",
        "commitment_timing_scatter",
        "wholecortex_timing_slopes",
    }
    assert all(p.is_file() for p in written)


def test_pretrial_and_individual_diffs_figures_draw_without_warnings(tmp_path: Path) -> None:
    analysis_root = tmp_path / "analysis"
    layout = StateSpaceAnalysisLayout(analysis_root)
    for path, val in {**analysis_tables(), **regional_tables()}.items():
        if path.startswith("_") or (isinstance(val, pd.DataFrame) and val.empty):
            continue
        if isinstance(val, pd.DataFrame):
            save_table(layout.table(*f"{path}.tsv".split("/")), val)
    rr_lh = np.array([[-2.0, 0, 0], [-1.0, 1, 0], [-1.0, 0, 1], [-2.0, 1, 1]])
    tris = np.array([[0, 1, 2], [1, 2, 3]], np.int32)
    sulc = np.array([1.0, 1, -1, -1])
    lh = (rr_lh, tris, np.array([0, 0, 0, 1], np.int32), sulc)
    rh = (rr_lh + [3.0, 0, 0], tris, np.array([2, 2, 2, 3], np.int32), sulc)
    surfaces = (lh, rh)
    out = tmp_path / "figures"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        written = [
            *reg_fig.post_error_pretrial_figure(layout, out, surfaces, SOURCES["beta"]),
            *reg_fig.previous_hand_carryover_figure(layout, out, surfaces, SOURCES["beta"]),
            *reg_fig.responder_associations_figure(layout, out),
            *reg_fig.pretrial_responder_maps_figure(layout, out, surfaces, SOURCES["beta"]),
        ]
    stems = {p.stem for p in written if p.suffix == ".pdf"}
    assert stems == {
        "post_error_pretrial",
        "previous_hand_carryover",
        "responder_associations",
        "pretrial_responder_maps",
    }
    assert all(p.is_file() for p in written)
