"""End-to-end tests for Stage 2 behavioral characterization workflow."""

from meg_tokens.core import ProjectConfig
from meg_tokens.io import DerivativeLayout, load_table
from meg_tokens.workflows import analyze_behavior
from meg_tokens.workflows.behavior_characterization import (
    analyze_behavior_characterization,
)

from tests.behavior.factories import stage_behavior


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


def test_characterization_writes_only_kept_tables_and_no_ssm_derivatives(tmp_path):
    """Characterization produces the 30 kept analysis tables, writes no removed
    or ``ssm*`` tables, and carries Greenhouse--Geisser columns in ANOVA stats."""
    project = ProjectConfig(data_root=tmp_path)
    stage_behavior(project.bids_root)
    analyze_behavior(project)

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
