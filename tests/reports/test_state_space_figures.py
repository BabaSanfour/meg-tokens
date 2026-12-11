"""The state-space figures draw from tiny synthetic tables."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from meg_tokens.analysis import state_space_stats as ss
from meg_tokens.core import constants as C
from meg_tokens.io import StateSpaceAnalysisLayout, StateSpaceLayout, save_table
from meg_tokens.workflows.state_space import _write_h5
from state_space import render_figures
from tests.test_state_space_analysis import _urg_df, _varied_commit_records


def _tiny_surfaces():
    rr_lh = np.array([[-2.0, 0.0, 0.0], [-1.0, 1.0, 0.0], [-1.0, 0.0, 1.0], [-2.0, 1.0, 1.0]])
    rr_rh, sulc = rr_lh + [3.0, 0.0, 0.0], np.array([1.0, 1.0, -1.0, -1.0])
    tris = np.array([[0, 1, 2], [1, 2, 3]], np.int32)
    r_lh, r_rh = np.array([0, 0, 0, 1], np.int32), np.array([2, 2, 2, 3], np.int32)
    return (rr_lh, tris, r_lh, sulc), (rr_rh, tris, r_rh, sulc)


def test_every_figure_is_drawn(tmp_path: Path) -> None:
    steps_root, analysis_root = tmp_path / "steps", tmp_path / "analysis"
    steps, layout = StateSpaceLayout(steps_root), StateSpaceAnalysisLayout(analysis_root)
    # Step 2 projections: condition means, and fifths of decision time on the go and press locks.
    times = np.linspace(-0.5, 0.5, 11)
    proj = dict(times=times, fit_scores=np.ones((4, 4, 11, 3)))
    q_names = [f"{sp}-q{k}" for sp in ("fast", "slow") for k in range(1, C.QUINTILE_COUNT + 1)]
    q_proj = dict(
        proj,
        quintile_scores=np.ones((4, 10, 11, 3)),
        quintile_names=np.array(q_names, "S"),
        quintile_dt_ms=np.tile(np.linspace(600.0, 1400.0, 5), 2) * np.ones((4, 1)),
    )
    for band in ("beta", C.BAND_NAMES[0]):
        groups = {
            "projections/decision": proj,
            "projections/enter": q_proj,
            "projections/go": q_proj,
        }
        _write_h5(
            steps.pca_band(band=band),
            {"fit_groups": np.array(list(C.FIT_GROUP_QUERIES), "S"), **groups},
            {"band": band},
        )
    save_table(steps.trial_summary(), pd.DataFrame({"subject": ["H01"], "lock": "decision"}))
    save_table(
        steps.trial_table(subject="H01", lock="decision"),
        pd.DataFrame({"motor_baseline_ms": [450.0]}),
    )
    for cell in C.FULL_STATE_SPACE_CELLS:
        cell_steps = layout.steps_layout(cell, base_steps_root=steps_root)
        cell_steps.pca_summary().parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            [(band, c, 2.5, 0.92, c < 3) for band in C.BAND_NAMES for c in (1, 2, 3)],
            columns="band component participation_ratio split_half_median_abs_cos "
            "split_half_pass".split(),
        ).to_csv(cell_steps.pca_summary(), sep="\t", index=False)
        for band in C.BAND_NAMES:
            _write_h5(
                cell_steps.pca_replication(band=band),
                {"split_half": {"abs_cosines": np.full((6, 3), 0.92)}},
                {"band": band},
            )
    # Analysis tables: three replicated beta components, PC1 named "urgency".
    rep_df = pd.DataFrame(
        [("beta", c, 0.3 / c, True, c, 1.0, 0) for c in (1, 2, 3)],
        columns="band component evr named matched_idx matched_abs_cos rank_shift".split(),
    )
    src = ["L_AVI_ROI-lh", "L_V1_ROI-lh", "R_4_ROI-rh", "R_V1_ROI-rh"]
    w = np.array([[0.9, 0.1, 0.4, -0.1], [0.1, 0.9, -0.2, 0.4], [0.2, -0.1, 0.9, -0.3]])
    anat_df, parcel_df = ss.compute_anatomical_loadings(
        "dss_sloreta", {"beta": w}, {"beta": src}, {"beta": [1, 2, 3]}
    )
    urg_df = _urg_df([("beta", 1, 9.0, True), ("beta", 2, 1.0, False), ("beta", 3, 1.0, False)])
    reg_df, slopes_df, _ = ss.compute_commitment_dt_regression(
        "dss_sloreta", _varied_commit_records(4), {"beta": [1]}, {("beta", 1): "urgency"}
    )
    tables = {
        ("components", "replication_summary.tsv"): rep_df,
        ("components", "anatomical_loadings.tsv"): anat_df,
        ("components", "parcel_loadings.tsv"): parcel_df,
        ("components", "naming_criteria.tsv"): ss.build_naming_criteria(
            "dss_sloreta", rep_df, anat_df, urg_df, pd.DataFrame()
        ),
        ("timecourses", "commit_level_vs_dt.tsv"): reg_df,
        ("timecourses", "commit_level_vs_dt_slopes.tsv"): slopes_df,
        ("timecourses", "shared_quintile_fast_vs_slow.tsv"): pd.DataFrame(
            [("beta", 1, "decision", "pre_500ms", 4, 0.4, 0.1, 0.7, 0.0246)],
            columns="band component lock window n_subjects mean_diff ci95_low ci95_high "
            "p_holm".split(),
        ),
        ("timecourses", "shared_quintile_fast_vs_slow_bins.tsv"): pd.DataFrame(
            [
                ("beta", 1, lk, win, f"H0{s}", b, sp, b + s + (sp == "Fast"), b / 2)
                for lk, win in (
                    ("decision", "pre_500ms"),
                    ("enter", "pre_500ms"),
                    ("decision", "pre_500ms_minus_pre_go"),
                )
                for s in range(1, 5)
                for b in range(1, C.QUINTILE_COUNT + 1)
                for sp in C.TASK_CONDITIONS
            ],
            columns="band component lock window subject bin speed mean_score mean_dt_s".split(),
        ),
    }
    for lk in ("decision", *C.QUINTILE_LOCKS):
        tables["timecourses", f"lock-{lk}_clusters.tsv"] = pd.DataFrame(
            [("beta", 1, "right_minus_left", -0.3, -0.1, 0.005, 0.01)],
            columns="band component contrast t_start_s t_end_s p_cluster q_fdr".split(),
        )
    for (sub, name), df in tables.items():
        save_table(layout.table(sub, name), df)

    written = render_figures(analysis_root, steps_root, surfaces=_tiny_surfaces())

    stems = {p.stem for p in written if p.suffix == ".pdf"}
    assert stems == {
        "components",
        "loading_maps",
        "timecourses",
        "fifths_go",
        "fifths_press",
        "urgency_fast_slow",
        "urgency_checks",
    }
    assert all(p.is_file() for p in written)
