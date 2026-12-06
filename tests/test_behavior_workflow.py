"""End-to-end tests for Stage 2 behavioral characterization workflow."""

import json

from meg_tokens.behavior.schema import CLASSIFICATION_COLUMNS, RAW_TRIAL_COLUMNS
from meg_tokens.behavior.tables import read_behavior_table
from meg_tokens.core import ProjectConfig
from meg_tokens.io import DerivativeLayout, load_table, save_table, sidecar_path
from meg_tokens.workflows.behavior_analysis import analyze_behavior
from meg_tokens.workflows.behavior_characterization import (
    analyze_behavior_characterization,
)
from meg_tokens.workflows.behavior_ingest import ingest_subject_behavior

from tests.behavior.factories import stage1_run, stage_behavior


EXPECTED_ANALYSES = {
    "choicehistory",
    "choicehistorystats",
    "choiceside",
    "choicesidestats",
    "conditionalaccuracy",
    "conditionclass",
    "conditionclasscontrasts",
    "conditionclassstats",
    "conditionorder",
    "conditionorderstats",
    "continuousevidence",
    "continuousevidenceprofile",
    "continuousevidencestats",
    "criterionscale",
    "criterionscaleprofile",
    "criterionscalestats",
    "dtdistribution",
    "dtdistributionstats",
    "dtgeometry",
    "dtgeometrystats",
    "extremedt",
    "individualcorrelations",
    "individualprofile",
    "lapses",
    "posterror",
    "posterrorstats",
    "reversecorrelation",
    "reversecorrelationstats",
    "spdcumulative",
    "withinblockdecile",
}

REMOVED_ANALYSES = {
    "conditionalaccuracystats",
    "continuousevidenceorder",
    "criteriondecline",
    "extremedttrials",
    "speciescomparison",
    "timeontask",
    "timeontaskstats",
    "urgency",
    "withinblockdecilestats",
}


def test_characterization_writes_only_kept_tables_and_no_ssm_derivatives(
    tmp_path, monkeypatch
):
    """Characterization produces the 30 kept analysis tables, writes no removed
    or ``ssm*`` tables, and carries Greenhouse--Geisser columns in ANOVA stats."""
    project = ProjectConfig(data_root=tmp_path)
    stage_behavior(project.bids_root)
    monkeypatch.chdir(tmp_path)
    stage2 = analyze_behavior(project)

    result = analyze_behavior_characterization(project)

    assert set(result.settings["analyses"]) == EXPECTED_ANALYSES
    assert not (set(result.settings["analyses"]) & REMOVED_ANALYSES)
    assert "sequential_sampling_subjects_missing" not in result.settings

    written = {path.name for path in result.outputs}
    assert not [name for name in written if "desc-ssm" in name], written

    layout = DerivativeLayout(project.bids_root)
    for name in REMOVED_ANALYSES | {
        "ssmcomparison",
        "ssmcomparisonstats",
        "ssmtimecourse",
        "ssmtrialpredictions",
    }:
        assert not layout.behavior_analysis(name).is_file(), name

    anova = load_table(layout.behavior_analysis("conditionclassstats"))
    assert {"gg_epsilon", "p_gg"}.issubset(anova.columns)

    for path in (*stage2.outputs, *result.outputs):
        meta = json.loads(sidecar_path(path).read_text(encoding="utf-8"))["metadata"]
        assert isinstance(meta.get("git_commit"), str) and len(meta["git_commit"]) == 40


def test_ingest_subject_behavior_drops_legacy_columns(tmp_path):
    """Re-ingesting staged raw BIDS tables drops legacy LabVIEW fields."""
    bids_root = tmp_path / "BIDS"
    raw = stage1_run(
        subject="H01",
        condition="Fast",
        run=1,
        raw_rts=[900.0, 1100.0],
    )[RAW_TRIAL_COLUMNS].copy()
    raw["tEnterCenter"] = [900, 900]
    raw["nTokenNum"] = [list(range(1, 16))] * len(raw)
    raw["nProb"] = [[0.5] * 15] * len(raw)

    staged = bids_root / "sub-H01" / "beh" / "sub-H01_task-tokens_acq-fast_run-1_beh.tsv"
    save_table(
        staged,
        raw,
        metadata={
            "stage": "raw_bids",
            "subject": "H01",
            "condition": "Fast",
            "run": 1,
            "acquisition_date": "180131",
            "source_file": "H01Fast1_180131.tdms",
        },
    )

    records = ingest_subject_behavior("H01", bids_root=bids_root, output_root=bids_root)
    assert len(records) == 1
    ingested = read_behavior_table(records[0]["output"])
    assert {"tEnterCenter", "nTokenNum", "nProb"}.isdisjoint(ingested.columns)
    assert list(ingested.columns) == [
        "subject",
        "condition",
        "run",
        "source_file",
        *RAW_TRIAL_COLUMNS,
        *CLASSIFICATION_COLUMNS,
        "rawRT",
        "isCorrect",
    ]
    assert len(ingested) == 2
