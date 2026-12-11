"""Every state-space figure is drawn from the synthetic participants of the statistics tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from meg_tokens.core import constants as C
from meg_tokens.io import StateSpaceAnalysisLayout, StateSpaceLayout, save_table
from meg_tokens.workflows.state_space import _write_h5
from state_space import render_figures
from tests.test_state_space_analysis import analysis_tables


def test_every_figure_is_drawn(tmp_path: Path) -> None:
    steps_root, analysis_root = tmp_path / "steps", tmp_path / "analysis"
    steps, layout = StateSpaceLayout(steps_root), StateSpaceAnalysisLayout(analysis_root)
    # Step 2 projections, PCA summary and split-half replication; Step 1 trial tables.
    q_names = [f"{sp}-q{k}" for sp in ("fast", "slow") for k in range(1, C.QUINTILE_COUNT + 1)]
    proj = dict(
        times=np.linspace(-0.5, 0.5, 11),
        fit_scores=np.ones((4, 4, 11, 3)),
        quintile_scores=np.ones((4, 10, 11, 3)),
        quintile_names=np.array(q_names, "S"),
        quintile_dt_ms=np.tile(np.linspace(600.0, 1400.0, 5), (4, 2)),
    )
    groups = {f"projections/{lk}": proj for lk in ("decision", *C.QUINTILE_LOCKS)}
    groups["fit_groups"] = np.array(list(C.FIT_GROUP_QUERIES), "S")
    for band in ("beta", C.BAND_NAMES[0]):
        _write_h5(steps.pca_band(band=band), groups, {"band": band})
    save_table(steps.trial_summary(), pd.DataFrame({"subject": ["H01"], "lock": "decision"}))
    trials = steps.trial_table(subject="H01", lock="decision")
    save_table(trials, pd.DataFrame({"motor_baseline_ms": [450.0]}))
    split_half = {"split_half": {"abs_cosines": np.full((6, 3), 0.92)}}
    summary = pd.DataFrame(
        [(band, c, 2.5, 0.92, c < 3) for band in C.BAND_NAMES for c in (1, 2, 3)],
        columns="band component participation_ratio split_half_median_abs_cos split_half_pass".split(),
    )
    for cell in C.FULL_STATE_SPACE_CELLS:
        cell_steps = layout.steps_layout(cell, base_steps_root=steps_root)
        cell_steps.pca_summary().parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(cell_steps.pca_summary(), sep="\t", index=False)
        for band in C.BAND_NAMES:
            _write_h5(cell_steps.pca_replication(band=band), split_half, {"band": band})
    for path, df in analysis_tables().items():
        save_table(layout.table(*f"{path}.tsv".split("/")), df)
    rr_lh = np.array([[-2.0, 0, 0], [-1.0, 1, 0], [-1.0, 0, 1], [-2.0, 1, 1]])
    tris, sulc = np.array([[0, 1, 2], [1, 2, 3]], np.int32), np.array([1.0, 1, -1, -1])
    lh = (rr_lh, tris, np.array([0, 0, 0, 1], np.int32), sulc)
    rh = (rr_lh + [3.0, 0, 0], tris, np.array([2, 2, 2, 3], np.int32), sulc)

    written = render_figures(analysis_root, steps_root, surfaces=(lh, rh))

    expected = "components loading_maps timecourses fifths_go fifths_press urgency_fast_slow"
    assert {p.stem for p in written if p.suffix == ".pdf"} == {*expected.split(), "urgency_checks"}
    assert all(p.is_file() for p in written)
