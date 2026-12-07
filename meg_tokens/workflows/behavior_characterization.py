"""Run the Stage 2b behavioral characterization analysis pipeline.

Consumes the canonical trial-feature and summary tables from
``analyze_behavior`` and writes subject-level and group-statistics tables for
distributions, design and session effects, criterion-scale comparisons,
reverse correlation, conditional accuracy, continuous early evidence,
trial-history effects, and individual differences. All analyses are computed
before any table is written; ``ssm*`` group derivatives are owned exclusively
by ``meg_tokens.workflows.sequential_sampling``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import pandas as pd

from meg_tokens.behavior.analyses.design_effects import (
    choice_side_statistics,
    choice_side_summary,
    condition_class_cells,
    condition_class_contrasts,
    condition_class_statistics,
    condition_order_effects,
    condition_order_statistics,
    extreme_decision_times,
    lapse_summary,
    within_block_decile_profile,
)
from meg_tokens.behavior.analyses.distributions import (
    decision_time_distribution_statistics,
    decision_time_distributions,
    decision_time_geometry,
    decision_time_geometry_statistics,
    spd_cumulative_distributions,
)
from meg_tokens.behavior.analyses.evidence import (
    conditional_accuracy_functions,
    continuous_evidence_effects,
    continuous_evidence_statistics,
    criterion_scale_comparison,
    criterion_scale_comparison_statistics,
    criterion_time_profile,
    early_evidence_profile,
    reverse_correlation,
    reverse_correlation_statistics,
)
from meg_tokens.behavior.analyses.individual import (
    individual_correlations,
    individual_profile,
)
from meg_tokens.behavior.analyses.sequential import (
    choice_history,
    choice_history_statistics,
    post_error_statistics,
    robust_post_error_slowing,
)
from meg_tokens.behavior.tables import read_trial_features
from meg_tokens.core import ProjectConfig, WorkflowResult
from meg_tokens.io import (
    DerivativeLayout,
    git_provenance,
    load_table,
    require_file,
    save_table,
)


def analyze_behavior_characterization(
    project: ProjectConfig,
    *,
    subjects: Optional[Sequence[str]] = None,
    neural_metrics_path: Optional[str | Path] = None,
) -> WorkflowResult:
    """Run the Stage 2b behavioral characterization pipeline over staged trial features."""
    layout = DerivativeLayout(
        project.bids_root,
        task=project.task,
    )
    features_path = layout.behavior_trial_features()
    summary_path = layout.behavior_summary()
    if not features_path.is_file():
        raise FileNotFoundError(
            "The trial-feature table is required by the behavioral characterization "
            f"analyses but does not exist: {features_path}. Run "
            "'meg-tokens behavior analyze' first."
        )
    features = read_trial_features(features_path)
    summary = load_table(
        require_file(summary_path, purpose="subject behavior summary")
    )

    excluded = set(project.subject_exclusions)
    if excluded:
        features = features.loc[~features["subject"].isin(excluded)]
        summary = summary.loc[~summary["subject"].isin(excluded)]
    if subjects:
        selected = {subject for subject in subjects}
        features = features.loc[features["subject"].isin(selected)]
        summary = summary.loc[summary["subject"].isin(selected)]
    if features.empty:
        raise ValueError(
            "No trial-feature rows remain after applying subject selection "
            "and exclusions"
        )

    neural_metrics = None
    if neural_metrics_path is not None:
        neural_path = Path(neural_metrics_path)
        separator = "\t" if neural_path.suffix == ".tsv" else ","
        neural_metrics = pd.read_csv(neural_path, sep=separator)

    dt_distributions = decision_time_distributions(features)
    dt_geometry = decision_time_geometry(features)
    cells = condition_class_cells(features)
    sides = choice_side_summary(features)
    decile_profile = within_block_decile_profile(features)
    order = condition_order_effects(features)
    lapses = lapse_summary(features)
    extreme_counts = extreme_decision_times(features)
    criterion_scale = criterion_scale_comparison(features)
    criterion_profile = criterion_time_profile(features)
    kernels = reverse_correlation(features)
    accuracy_functions = conditional_accuracy_functions(features)
    evidence = continuous_evidence_effects(features)
    evidence_profile = early_evidence_profile(features)
    post_error = robust_post_error_slowing(features)
    history = choice_history(features)
    profile = individual_profile(
        summary,
        criterion_scale=criterion_scale,
        evidence=evidence,
        lapses=lapses,
        neural_metrics=neural_metrics,
    )

    tables: dict[str, pd.DataFrame] = {
        "spdcumulative": spd_cumulative_distributions(features),
        "dtdistribution": dt_distributions,
        "dtdistributionstats": decision_time_distribution_statistics(dt_distributions),
        "dtgeometry": dt_geometry,
        "dtgeometrystats": decision_time_geometry_statistics(dt_geometry),
        "conditionclass": cells,
        "conditionclassstats": condition_class_statistics(cells),
        "conditionclasscontrasts": condition_class_contrasts(cells),
        "choiceside": sides,
        "choicesidestats": choice_side_statistics(sides),
        "withinblockdecile": decile_profile,
        "conditionorder": order,
        "conditionorderstats": condition_order_statistics(order),
        "lapses": lapses,
        "extremedt": extreme_counts,
        "criterionscale": criterion_scale,
        "criterionscaleprofile": criterion_profile,
        "criterionscalestats": criterion_scale_comparison_statistics(
            criterion_scale, criterion_profile
        ),
        "reversecorrelation": kernels,
        "reversecorrelationstats": reverse_correlation_statistics(kernels),
        "conditionalaccuracy": accuracy_functions,
        "continuousevidence": evidence,
        "continuousevidenceprofile": evidence_profile,
        "continuousevidencestats": continuous_evidence_statistics(
            evidence, evidence_profile
        ),
        "posterror": post_error,
        "posterrorstats": post_error_statistics(post_error),
        "choicehistory": history,
        "choicehistorystats": choice_history_statistics(history),
        "individualprofile": profile,
        "individualcorrelations": individual_correlations(profile),
    }

    analysis_subjects = sorted(features["subject"].unique())
    provenance = git_provenance()
    outputs = []
    for name, table in tables.items():
        output_path = layout.behavior_analysis(name)
        save_table(
            output_path,
            table,
            metadata={
                "stage": "behavior_characterization_analysis",
                "analysis": name,
                "subjects": analysis_subjects,
                "excluded_subjects": sorted(excluded),
                "inference": (
                    "per-subject fit followed by a group test on the fitted "
                    "values (two-stage summary statistics)"
                ),
                "input_files": [str(features_path), str(summary_path)],
                **provenance,
            },
        )
        outputs.append(output_path)

    return WorkflowResult(
        stage="behavior_characterization_analysis",
        inputs=(features_path, summary_path),
        outputs=tuple(outputs),
        settings={
            "subjects": analysis_subjects,
            "excluded_subjects": sorted(excluded),
            "n_subjects": len(analysis_subjects),
            "n_trials": int(len(features)),
            "analyses": sorted(tables),
        },
    )
