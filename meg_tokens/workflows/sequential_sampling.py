"""Sequential-sampling model fitting and the Thura et al. (2012) mechanistic
comparison: the primary per-subject fit, pooling/aggregation, held-out
evaluation, recovery, and robustness stages.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
import hashlib
import json
from importlib.metadata import PackageNotFoundError, version
import sys
from typing import Any, Mapping, Optional, Sequence

import pandas as pd

from meg_tokens.behavior.analyses.sequential_sampling import (
    DEFAULT_SETTINGS,
    FIT_MAXITER,
    FIT_N_STARTS,
    FIT_SEED,
    HESSIAN_MIN_SOLVER_STEPS,
    HESSIAN_STEP_FRACTION,
    MECHANISTIC_MODELS,
    MINIMUM_FIT_TRIALS,
    MIXTURE_COEF,
    MODEL_PARAMETERS,
    ROBUSTNESS_CONFIGURATIONS,
    TIME_COURSE_STEP_S,
    TOKEN_INTERVAL_S,
    FitSettings,
    boundary_convergence_audit,
    fit_sequential_sampling_models,
    fitted_distribution_check_statistics,
    fitted_predictions,
    heldout_model_evaluation,
    heldout_model_statistics,
    heldout_pairwise_model_statistics,
    mechanistic_model_statistics,
    model_recovery,
    model_recovery_confusion,
    parameter_recovery,
    parameter_recovery_statistics,
    robustness_grid,
    robustness_statistics,
    urgency_condition_contrast,
)
from meg_tokens.behavior.analyses.sequential_sampling.evaluation import (
    robustness_settings,
)
from meg_tokens.behavior.tables import read_trial_features
from meg_tokens.core import ProjectConfig, WorkflowResult
from meg_tokens.io import (
    DerivativeLayout,
    git_provenance,
    load_table,
    require_file,
    save_table,
    sidecar_path,
)


_REPO_ROOT = Path(__file__).resolve().parents[2]


def _source_tree_sha256() -> str:
    """Hash the Python and shell sources that define this analysis."""
    paths = sorted(
        path
        for base in (_REPO_ROOT / "meg_tokens", _REPO_ROOT / "scripts")
        if base.exists()
        for path in base.rglob("*")
        if path.is_file() and path.suffix in {".py", ".sh"}
    )
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path.relative_to(_REPO_ROOT)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _solver_metadata(
    settings: FitSettings,
    *,
    timecourse_dt_s: float | None = None,
) -> dict[str, object]:
    """Solver configuration recorded in a model provenance sidecar."""
    solver: dict[str, object] = {
        "t_dur_s": settings.t_dur_s,
        "dt_s": settings.solver_step_s,
        "state_grid_step": settings.solver_step_s,
        "state_grid_units": "decision-variable/noise units (not seconds)",
        "boundary": "absorbing finite-grid first passage",
        "overshoot_correction": "none; no separate correction beyond the numerical grid",
    }
    if timecourse_dt_s is not None:
        solver["timecourse_dt_s"] = timecourse_dt_s
    return solver


def _settings_metadata(
    settings: FitSettings,
    *,
    timecourse_dt_s: float | None = None,
) -> dict[str, object]:
    """Filter, solver, and parameter-range metadata for one FitSettings."""
    return {
        "filter_tau_s": settings.filter_tau_s,
        "solver": _solver_metadata(settings, timecourse_dt_s=timecourse_dt_s),
        "parameter_ranges": {
            name: list(bounds) for name, bounds in settings.parameter_ranges.items()
        },
    }


def _robustness_configuration_settings(
    configurations: Sequence[str] = ROBUSTNESS_CONFIGURATIONS,
) -> dict[str, FitSettings]:
    """Map each robustness configuration name to its FitSettings."""
    return {name: robustness_settings(name) for name in configurations}


def _model_provenance(
    *,
    settings: FitSettings | None = None,
    configuration_settings: Mapping[str, FitSettings] | None = None,
    timecourse_dt_s: float | None = None,
) -> dict[str, object]:
    """Shared model, solver, likelihood, and software provenance."""
    if settings is not None and configuration_settings is not None:
        raise ValueError("pass either settings or configuration_settings, not both")
    software = {}
    for name in ("pyddm", "numpy", "pandas", "scipy"):
        try:
            software[name] = version(name)
        except PackageNotFoundError:
            software[name] = "unavailable"
    provenance: dict[str, object] = {
        "model_parameters": {model: list(names) for model, names in MODEL_PARAMETERS.items()},
        "condition_parameterization": (
            "parameters are fit separately within each subject × condition × "
            "model cell; pooled statistics are subject-level"
        ),
        "timing": {
            "token_interval_s": TOKEN_INTERVAL_S,
            "decision_time_origin": "go cue; dt_ms is tEnterTarget - tGO minus the hand's motor baseline",
            "evidence_step_k_at_s": "0.2 * k (first token about 0.214 s after the go cue)",
            "evidence_after_last_token": "hold",
        },
        "likelihood": {
            "loss": "PyDDM LossLikelihood",
            "mixture_coef": MIXTURE_COEF,
            "mixture_distribution": "uniform contaminant over [0, t_dur_s], the same horizon for every fit",
        },
        "fit_seed": FIT_SEED,
        "optimizer": {
            "method": "scipy differential_evolution via pyddm.fit_adjust_model",
            "maxiter": FIT_MAXITER,
            "converged": "finite best objective and no iteration-limit stop",
        },
        **git_provenance(),
        "source_tree_sha256": _source_tree_sha256(),
        "python": sys.version,
        "software": software,
    }
    if configuration_settings is not None:
        provenance["configuration_settings"] = {
            name: _settings_metadata(cfg_settings, timecourse_dt_s=timecourse_dt_s)
            for name, cfg_settings in configuration_settings.items()
        }
    else:
        resolved_settings = DEFAULT_SETTINGS if settings is None else settings
        provenance.update(_settings_metadata(resolved_settings, timecourse_dt_s=timecourse_dt_s))
    return provenance


def _selected_features(
    project: ProjectConfig,
    subjects: Optional[Sequence[str]],
) -> tuple[pd.DataFrame, Path, list[str], list[str]]:
    """Load the trial-feature table and apply exclusions and subject selection.

    Returns the selected rows, the path they were read from (for
    provenance), the sorted retained subjects, and the sorted excluded
    subjects. Shared by every stage below so eligibility/exclusion logic
    cannot drift between the primary fit and its downstream stages.
    """
    layout = DerivativeLayout(project.bids_root, task=project.task)
    path = layout.behavior_trial_features()
    features = read_trial_features(require_file(path, purpose="trial features"))
    excluded = set(project.subject_exclusions)
    if excluded:
        features = features.loc[~features["subject"].isin(excluded)]
    if subjects:
        wanted = {subject for subject in subjects}
        features = features.loc[features["subject"].isin(wanted)]
    if features.empty:
        raise ValueError(
            "No trial-feature rows remain after applying subject selection "
            "and exclusions"
        )
    return features, path, sorted(features["subject"].astype(str).unique()), sorted(excluded)


def _ssm_fit_metadata(
    *,
    models: tuple[str, ...],
    n_jobs: int,
    n_starts: int = FIT_N_STARTS,
    features_path: Path,
    excluded: set[str],
) -> dict[str, object]:
    """Return complete reproducibility metadata for subject-level SSM fits."""
    return {
        "stage": "behavior_characterization_analysis",
        "analysis": "ssm mechanistic model fit",
        "models": list(models),
        "input_files": [str(features_path)],
        "excluded_subjects": sorted(excluded),
        "minimum_fit_trials": MINIMUM_FIT_TRIALS,
        "n_jobs": n_jobs,
        "n_starts": n_starts,
        "uncertainty": {
            "final_full_data": "finite-difference observed-information Hessian",
            "hessian_step_fraction_of_range": HESSIAN_STEP_FRACTION,
            "hessian_min_nondecision_solver_steps": HESSIAN_MIN_SOLVER_STEPS,
            "parameters_at_range_limit": "held at estimate; standard error NaN",
            "outside_final_full_data": "disabled for held-out/recovery/robustness",
        },
        **_model_provenance(timecourse_dt_s=TIME_COURSE_STEP_S),
    }


def fit_subject_sequential_sampling(
    project: ProjectConfig,
    *,
    subjects: Optional[Sequence[str]] = None,
    n_jobs: int = 1,
    models: tuple[str, ...] = MECHANISTIC_MODELS,
    conditions: Optional[Sequence[str]] = None,
) -> WorkflowResult:
    """Fit sequential-sampling models with :data:`FIT_N_STARTS` starts per cell.

    Writes per-subject (or per-subject-and-condition when ``conditions`` is
    given) fit and prediction tables; :func:`aggregate_mechanistic_fits`
    validates and pools them into group derivatives.
    """
    layout = DerivativeLayout(project.bids_root, task=project.task)
    features, features_path, _, excluded = _selected_features(project, subjects)
    fits = fit_sequential_sampling_models(
        features, n_jobs=n_jobs, models=models, n_starts=FIT_N_STARTS,
        conditions=conditions,
    )
    time_courses, trial_predictions, distribution_checks = fitted_predictions(features, fits)

    written = {
        "ssmcomparison": fits,
        "ssmtimecourse": time_courses,
        "ssmtrialpredictions": trial_predictions,
        "ssmdistributionchecks": distribution_checks,
    }
    provenance = _ssm_fit_metadata(
        models=models,
        n_jobs=n_jobs,
        n_starts=FIT_N_STARTS,
        features_path=features_path,
        excluded=set(excluded),
    )
    outputs = []
    # Whole-subject runs write one table per analysis; condition runs write one
    # per analysis and condition.
    parts = [None] if conditions is None else sorted(set(conditions))
    for subject in sorted(fits["subject"].astype(str).unique()):
        for (name, table), part in ((item, part) for item in written.items() for part in parts):
            if table.empty:
                continue
            rows = table.loc[table["subject"].astype(str) == subject]
            if part is not None:
                rows = rows.loc[rows["condition"].astype(str) == part]
                if rows.empty:
                    continue
            output_path = layout.behavior_subject_analysis(
                subject, name if part is None else f"{name}{part}"
            )
            save_table(
                output_path,
                rows.reset_index(drop=True),
                metadata={
                    **provenance,
                    "analysis": name,
                    "subjects": [subject],
                    "inference": (
                        "maximum-likelihood fit per subject, condition and "
                        "model; pooled by dedicated Thura et al. aggregation"
                    ),
                },
            )
            outputs.append(output_path)
    return WorkflowResult(
        stage="behavior_sequential_sampling_fit",
        inputs=(features_path,),
        outputs=tuple(outputs),
        settings={
            "subjects": sorted(fits["subject"].astype(str).unique()),
            "n_jobs": n_jobs,
            "models": list(models),
            "n_starts": FIT_N_STARTS,
            "conditions": None if conditions is None else sorted(set(conditions)),
            "n_converged_fits": int(fits["converged"].sum()),
        },
    )


def _write(
    layout,
    name: str,
    table: pd.DataFrame,
    *,
    inputs: list[Path],
    subjects: list[str],
    excluded: list[str] | None = None,
    subject_level: bool = False,
    provenance: Mapping[str, Any] | None = None,
    settings: FitSettings | None = None,
    configuration_settings: Mapping[str, FitSettings] | None = None,
):
    path = (
        layout.behavior_subject_analysis(subjects[0], name)
        if subject_level and len(subjects) == 1
        else layout.behavior_analysis(name)
    )
    def values(column: str) -> list:
        if column not in table:
            return []
        return sorted(pd.to_numeric(table[column], errors="coerce").dropna().astype(int).unique().tolist())

    if "recovery" in name:
        stage = "thura2012_recovery"
        eligibility_scope = "synthetic simulations on each source cell's eligible trials and token paths"
    elif name.startswith("ssmrobustness"):
        stage = "thura2012_robustness"
        eligibility_scope = "canonical primary_analysis_eligible; named robustness configuration is stored in the table"
    else:
        stage = "thura2012_mechanistic_evaluation"
        eligibility_scope = "canonical primary_analysis_eligible; non-positive dt excluded only by first-passage scoring"
    metadata = {
        "stage": stage,
        "analysis": name,
        "subjects": subjects,
        "excluded_subjects": excluded or [],
        "input_files": [str(value) for value in inputs],
        "models": list(MECHANISTIC_MODELS),
        **_model_provenance(
            settings=settings,
            configuration_settings=configuration_settings,
        ),
        "n_starts": values("n_starts"),
        "simulation_seeds": values("simulation_seed"),
        "recovery_repetition_indices": values("repetition"),
        "uncertainty": "observed-information finite-difference Hessian for final full-data fits; disabled for held-out/recovery/robustness candidates",
        "eligibility": eligibility_scope,
        "source": "Thura et al. (2012), doi:10.1152/jn.01071.2011",
    }
    if provenance:
        metadata.update(dict(provenance))
    save_table(
        path,
        table.reset_index(drop=True),
        metadata=metadata,
    )
    return path


def _validate_heldout_coverage(
    heldout: pd.DataFrame,
    *,
    subjects: Sequence[str],
    folds: int,
) -> None:
    """Require exactly one held-out row for every subject/cell/model/fold."""
    required = {"subject", "condition", "model", "fold"}
    missing_columns = sorted(required.difference(heldout.columns))
    if missing_columns:
        raise ValueError(f"held-out derivative is missing coverage columns: {missing_columns}")
    conditions = ("all", "fast", "slow")
    expected = {
        (str(subject), condition, model, fold)
        for subject in subjects
        for condition in conditions
        for model in MECHANISTIC_MODELS
        for fold in range(int(folds))
    }
    observed: set[tuple[str, str, str, int]] = set()
    malformed = 0
    for row in heldout[["subject", "condition", "model", "fold"]].itertuples(index=False):
        try:
            fold = int(row.fold)
        except (TypeError, ValueError):
            malformed += 1
            continue
        observed.add((str(row.subject), str(row.condition).lower(), str(row.model), fold))
    if malformed or observed != expected or len(heldout) != len(expected):
        missing = sorted(expected - observed)
        extra = sorted(observed - expected)
        raise ValueError(
            "held-out coverage is incomplete: "
            f"expected {len(expected)} keys, observed {len(observed)}, "
            f"malformed={malformed}, missing={missing[:8]}, extra={extra[:8]}"
        )


def _complete_fits(layout: DerivativeLayout, subjects: Sequence[str]) -> tuple[pd.DataFrame, Path]:
    """The pooled fit table for ``subjects``, required to hold every cell."""
    path = layout.behavior_analysis("ssmcomparison")
    fits = load_table(require_file(path, purpose="complete mechanistic model fits"))
    fits = fits.loc[fits["subject"].astype(str).isin(subjects)].copy()
    expected = len(subjects) * 3 * len(MECHANISTIC_MODELS)
    if len(fits) != expected:
        raise ValueError(f"expected {expected} complete fit rows, found {len(fits)}")
    return fits, path


def evaluate_thura2012(
    project: ProjectConfig,
    *,
    subjects: Optional[Sequence[str]] = None,
    folds: int = 3,
    n_jobs: int = 1,
) -> WorkflowResult:
    """Run held-out evaluation with :data:`FIT_N_STARTS` starts per fold.

    Subject-scoped runs (``subjects is not None``) write only ``ssmheldout``;
    group-level runs also write ``ssmboundaryaudit``, ``ssmheldoutstats``, and
    ``ssmheldoutpairwise``.
    """
    layout = DerivativeLayout(project.bids_root, task=project.task)
    features, features_path, selected_subjects, excluded = _selected_features(project, subjects)
    fits: pd.DataFrame | None = None
    fit_path: Path | None = None
    if subjects is None:
        fits, fit_path = _complete_fits(layout, selected_subjects)
    aggregate = heldout_model_evaluation(
        features,
        models=MECHANISTIC_MODELS,
        folds=folds,
        n_starts=FIT_N_STARTS,
        n_jobs=n_jobs,
    )
    _validate_heldout_coverage(aggregate, subjects=selected_subjects, folds=folds)
    if subjects is not None:
        inputs = [features_path]
        tables = {"ssmheldout": aggregate}
    else:
        assert fits is not None and fit_path is not None
        inputs = [features_path, fit_path]
        tables = {
            "ssmheldout": aggregate,
            "ssmboundaryaudit": boundary_convergence_audit(fits),
            "ssmheldoutstats": heldout_model_statistics(aggregate),
            "ssmheldoutpairwise": heldout_pairwise_model_statistics(aggregate),
        }
    outputs = [
        _write(
            layout,
            name,
            table,
            inputs=inputs,
            subjects=selected_subjects,
            excluded=excluded,
            subject_level=subjects is not None,
        )
        for name, table in tables.items()
    ]
    return WorkflowResult(
        stage="thura2012_mechanistic_evaluation",
        inputs=tuple(inputs),
        outputs=tuple(outputs),
        settings={
            "subjects": selected_subjects,
            "models": list(MECHANISTIC_MODELS),
            "folds": folds,
            "n_starts": FIT_N_STARTS,
        },
    )


_EVALUATION_TABLES = ("ssmheldout",)


def aggregate_mechanistic_evaluation(
    project: ProjectConfig,
    *,
    folds: int = 3,
) -> WorkflowResult:
    """Merge subject-array held-out tables and compute group-level statistics."""
    layout = DerivativeLayout(project.bids_root, task=project.task)
    _, features_path, subjects, excluded = _selected_features(project, None)
    fits, fit_path = _complete_fits(layout, subjects)
    pooled: dict[str, list[pd.DataFrame]] = {name: [] for name in _EVALUATION_TABLES}
    paths_by_subject: dict[str, list[Path]] = {subject: [] for subject in subjects}
    inputs = [features_path, fit_path]
    for subject in subjects:
        for name in _EVALUATION_TABLES:
            path = require_file(
                layout.behavior_subject_analysis(subject, name),
                purpose="subject evaluation derivative",
            )
            table = load_table(path)
            inputs.append(path)
            paths_by_subject[subject].append(path)
            if table.empty:
                raise ValueError(f"empty {name} derivative for {subject}: {path}")
            _validate_primary_fit_diagnostics(
                table, subject=subject, required_n_starts=FIT_N_STARTS
            )
            if "subject" not in table:
                table.insert(0, "subject", subject)
            pooled[name].append(table)
    accepted_provenance = _validate_subject_provenance(
        paths_by_subject, require_commit=False
    )
    tables = {
        name: pd.concat(values, ignore_index=True) if values else pd.DataFrame()
        for name, values in pooled.items()
    }
    heldout = tables["ssmheldout"]
    _validate_heldout_coverage(heldout, subjects=subjects, folds=folds)
    tables.update({
        "ssmboundaryaudit": boundary_convergence_audit(fits),
        "ssmheldoutstats": heldout_model_statistics(heldout),
        "ssmheldoutpairwise": heldout_pairwise_model_statistics(heldout),
    })
    outputs = [
        _write(
            layout,
            name,
            table,
            inputs=inputs,
            subjects=subjects,
            excluded=excluded,
            provenance=accepted_provenance,
        )
        for name, table in tables.items()
    ]
    return WorkflowResult(
        stage="thura2012_mechanistic_evaluation_aggregation",
        inputs=tuple(inputs),
        outputs=tuple(outputs),
        settings={
            "subjects": subjects,
            "tables": list(tables),
            "models": list(MECHANISTIC_MODELS),
            "folds": folds,
            **accepted_provenance,
        },
    )


def _validate_primary_fit_diagnostics(
    fit_table: pd.DataFrame,
    *,
    subject: str,
    required_n_starts: int = FIT_N_STARTS,
) -> None:
    """Reject smoke/legacy fits before production pooling.

    The subject array is deliberately restartable, so an old one-start smoke
    derivative can otherwise look structurally complete and silently
    contaminate the group table.  Production pooling requires every cell to
    carry the full requested restart diagnostics, including one objective and
    convergence flag per start.
    """
    required_columns = {
        "n_starts",
        "optimizer_success",
        "boundary_hit",
        "boundary_parameters",
        "start_objectives",
        "start_converged",
        "fit_error",
    }
    missing = sorted(required_columns.difference(fit_table.columns))
    if missing:
        raise ValueError(f"incomplete mechanistic fit for {subject}: missing diagnostics {missing}")
    starts = pd.to_numeric(fit_table["n_starts"], errors="coerce")
    if starts.isna().any() or not starts.eq(required_n_starts).all():
        observed = sorted(starts.dropna().astype(int).unique().tolist())
        raise ValueError(
            f"incomplete mechanistic fit for {subject}: expected n_starts={required_n_starts}, "
            f"observed {observed}"
        )
    for row_index, row in fit_table.iterrows():
        for field in ("start_objectives", "start_converged"):
            raw = row[field]
            try:
                values = json.loads(raw) if isinstance(raw, str) else raw
            except (TypeError, ValueError, json.JSONDecodeError) as error:
                raise ValueError(
                    f"incomplete mechanistic fit for {subject} row {row_index}: invalid {field}"
                ) from error
            if not isinstance(values, dict) or len(values) != required_n_starts:
                count = len(values) if isinstance(values, dict) else 0
                raise ValueError(
                    f"incomplete mechanistic fit for {subject} row {row_index}: "
                    f"{field} has {count} starts, expected {required_n_starts}"
                )


def _subject_fit_provenance(
    path: Path,
    *,
    subject: str,
    require_commit: bool = True,
) -> tuple[str, str]:
    """Read and validate the source identity stored beside one fit table."""
    metadata_path = sidecar_path(path)
    if not metadata_path.is_file():
        raise ValueError(f"missing fit provenance sidecar for {subject}: {metadata_path}")
    try:
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata = payload.get("metadata", {})
    except (AttributeError, OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid fit provenance sidecar for {subject}: {metadata_path}") from error
    if not isinstance(metadata, Mapping):
        raise ValueError(f"invalid fit provenance sidecar for {subject}: {metadata_path}")
    source_hash = metadata.get("source_tree_sha256")
    commit = metadata.get("git_commit")
    if not isinstance(source_hash, str) or not source_hash:
        raise ValueError(f"fit provenance sidecar for {subject} has no source_tree_sha256")
    if require_commit:
        if not isinstance(commit, str) or not commit:
            raise ValueError(f"fit provenance sidecar for {subject} has no git_commit")
    else:
        if commit is None:
            commit = ""
        elif not isinstance(commit, str):
            raise ValueError(f"fit provenance sidecar for {subject} has invalid git_commit")
    return source_hash, commit


def _validate_subject_provenance(
    paths_by_subject: Mapping[str, Sequence[Path]],
    *,
    require_commit: bool = True,
) -> dict[str, object]:
    """Validate that every per-subject derivative comes from one source tree."""
    hashes: dict[str, set[str]] = {}
    commits: set[str] = set()
    for subject, paths in paths_by_subject.items():
        if not paths:
            raise ValueError(f"no provenance files recorded for {subject}")
        subject_hashes: set[str] = set()
        for path in paths:
            source_hash, commit = _subject_fit_provenance(
                path, subject=subject, require_commit=require_commit
            )
            subject_hashes.add(source_hash)
            if commit:
                commits.add(commit)
        if len(subject_hashes) != 1:
            raise ValueError(
                f"per-subject derivatives for {subject} come from different source trees: "
                f"{sorted(subject_hashes)}"
            )
        hashes[subject] = subject_hashes
    all_hashes = {value for values in hashes.values() for value in values}
    if len(all_hashes) != 1:
        raise ValueError(
            "subject derivatives were generated by different source trees: "
            f"{ {subject: next(iter(values)) for subject, values in hashes.items()} }"
        )
    if len(commits) > 1:
        raise ValueError(
            "subject derivatives were generated from different git commits: "
            f"{sorted(commits)}"
        )
    accepted_hash = next(iter(all_hashes))
    accepted_commit = next(iter(commits)) if commits else ""
    return {
        "accepted_subject_count": len(paths_by_subject),
        "accepted_subject_source_tree_sha256": accepted_hash,
        "accepted_subject_git_commit": accepted_commit,
        "required_n_starts": FIT_N_STARTS,
    }


def aggregate_mechanistic_fits(project: ProjectConfig) -> WorkflowResult:
    """Pool only complete subject SSM outputs; never rewrite other analyses."""
    layout = DerivativeLayout(project.bids_root, task=project.task)
    _, features_path, subjects, excluded = _selected_features(project, None)
    names = ("ssmcomparison", "ssmtimecourse", "ssmtrialpredictions", "ssmdistributionchecks")
    pooled: dict[str, list[pd.DataFrame]] = {name: [] for name in names}
    inputs = [features_path]
    missing = []
    subject_provenance: dict[str, tuple[str, str]] = {}
    def subject_tables(subject: str, name: str) -> tuple[list[Path], Optional[pd.DataFrame]]:
        """One subject's table: the whole-subject file, or its three condition files."""
        whole = layout.behavior_subject_analysis(subject, name)
        if whole.is_file():
            return [whole], load_table(whole)
        parts = [
            layout.behavior_subject_analysis(subject, f"{name}{condition}")
            for condition in ("all", "fast", "slow")
        ]
        found = [path for path in parts if path.is_file()]
        if not found:
            return [], None
        return found, pd.concat([load_table(path) for path in found], ignore_index=True)

    for subject in subjects:
        fit_paths, fit_table = subject_tables(subject, "ssmcomparison")
        if fit_table is None:
            missing.append(subject)
            continue
        expected_keys = {
            (condition, model)
            for condition in ("all", "fast", "slow")
            for model in MECHANISTIC_MODELS
        }
        observed_keys = set(zip(fit_table.get("condition", []), fit_table.get("model", [])))
        if len(fit_table) != len(expected_keys) or observed_keys != expected_keys:
            raise ValueError(
                f"incomplete mechanistic fit for {subject}: expected {len(expected_keys)} rows"
            )
        _validate_primary_fit_diagnostics(fit_table, subject=subject, required_n_starts=FIT_N_STARTS)
        identities = {_subject_fit_provenance(path, subject=subject) for path in fit_paths}
        if len(identities) != 1:
            raise ValueError(f"condition fits for {subject} come from different source trees: {identities}")
        subject_provenance[subject] = next(iter(identities))
        for name in names:
            paths, table = subject_tables(subject, name)
            if table is None:
                raise FileNotFoundError(f"missing {name} for {subject}")
            pooled[name].append(table)
            inputs.extend(paths)
    if missing:
        raise ValueError(f"subject fit array incomplete; missing subjects: {missing}")
    tables = {name: pd.concat(values, ignore_index=True) for name, values in pooled.items()}
    fits = tables["ssmcomparison"]
    provenance_values = set(subject_provenance.values())
    if len(provenance_values) != 1:
        raise ValueError(
            "subject mechanistic fits were generated by different source trees: "
            f"{subject_provenance}"
        )
    accepted_hash, accepted_commit = next(iter(provenance_values))
    accepted_provenance = {
        "accepted_subject_count": len(subject_provenance),
        "accepted_subject_source_tree_sha256": accepted_hash,
        "accepted_subject_git_commit": accepted_commit,
        "primary_fit_required_n_starts": FIT_N_STARTS,
    }
    write = partial(
        _write, layout, inputs=inputs, subjects=subjects, excluded=excluded
    )
    outputs = [
        write(name, table, provenance=accepted_provenance)
        for name, table in tables.items()
    ]
    stats_table = pd.concat(
        [mechanistic_model_statistics(fits), urgency_condition_contrast(fits)],
        ignore_index=True,
    )
    outputs.append(write("ssmcomparisonstats", stats_table, provenance=accepted_provenance))
    outputs.append(write(
        "ssmdistributioncheckstats",
        fitted_distribution_check_statistics(tables["ssmdistributionchecks"]),
        provenance=accepted_provenance,
    ))
    return WorkflowResult(
        stage="thura2012_mechanistic_fit_aggregation",
        inputs=tuple(inputs),
        outputs=tuple(outputs),
        settings={
            "subjects": subjects,
            "n_fit_rows": int(len(fits)),
            "models": list(MECHANISTIC_MODELS),
            **accepted_provenance,
        },
    )


def run_recovery_stage(
    project: ProjectConfig,
    *,
    repetitions: int = 12,
    repetition_index: int | None = None,
    n_jobs: int = 1,
) -> WorkflowResult:
    """Run one or all deterministic recovery truth points with :data:`FIT_N_STARTS` starts.

    When ``repetition_index`` is given, writes only the raw repetition tables
    ``ssmparameterrecoveryrepNNN`` and ``ssmmodelrecoveryrepNNN``; summary
    statistics are written only for full runs or by
    :func:`aggregate_recovery_stage`.
    """
    if repetitions < 8:
        raise ValueError("recovery requires at least 8 truth repetitions")
    if repetition_index is not None and not 0 <= repetition_index < repetitions:
        raise ValueError("repetition_index must lie within repetitions")
    layout = DerivativeLayout(project.bids_root, task=project.task)
    features, features_path, subjects, excluded = _selected_features(project, None)
    fit_path = layout.behavior_analysis("ssmcomparison")
    truth_fits = load_table(
        require_file(fit_path, purpose="accepted fits supplying recovery truths")
    )
    inputs = [features_path, fit_path]
    indices = (repetition_index,) if repetition_index is not None else None
    common = dict(
        repetitions=repetitions,
        repetition_indices=indices,
        n_starts=FIT_N_STARTS,
        n_jobs=n_jobs,
    )
    parameter = parameter_recovery(features, truth_fits, **common)
    model = model_recovery(features, truth_fits, **common)
    expected_parameter_rows = sum(
        len(MODEL_PARAMETERS[model_name]) for model_name in MECHANISTIC_MODELS
    ) * (1 if repetition_index is not None else repetitions)
    expected_model_rows = len(MECHANISTIC_MODELS) ** 2 * (
        1 if repetition_index is not None else repetitions
    )
    if len(parameter) != expected_parameter_rows or len(model) != expected_model_rows:
        raise ValueError(
            "recovery row-count validation failed: "
            f"parameter={len(parameter)}/{expected_parameter_rows}, "
            f"model={len(model)}/{expected_model_rows}"
        )
    write = partial(
        _write, layout, inputs=inputs, subjects=subjects, excluded=excluded
    )
    if repetition_index is not None:
        suffix = f"rep{repetition_index:03d}"
        outputs = [
            write("ssmparameterrecovery" + suffix, parameter),
            write("ssmmodelrecovery" + suffix, model),
        ]
    else:
        outputs = [
            write("ssmparameterrecovery", parameter),
            write("ssmparameterrecoverystats", parameter_recovery_statistics(parameter)),
            write("ssmmodelrecovery", model),
            write("ssmmodelrecoverystats", model_recovery_confusion(model)),
        ]
    return WorkflowResult(
        stage="thura2012_recovery",
        inputs=tuple(inputs),
        outputs=tuple(outputs),
        settings={
            "repetitions": repetitions,
            "repetition_index": repetition_index,
            "n_starts": FIT_N_STARTS,
            "expected_parameter_rows": expected_parameter_rows,
            "expected_model_rows": expected_model_rows,
            "models": list(MECHANISTIC_MODELS),
        },
    )


def aggregate_recovery_stage(
    project: ProjectConfig,
    *,
    repetitions: int = 12,
) -> WorkflowResult:
    """Validate and merge repetition-scoped recovery array derivatives."""
    if repetitions < 8:
        raise ValueError("recovery requires at least 8 truth repetitions")
    layout = DerivativeLayout(project.bids_root, task=project.task)
    _, features_path, subjects, excluded = _selected_features(project, None)
    expected = {
        "ssmparameterrecovery": (
            ("true_model", "parameter"),
            {(model, name) for model in MECHANISTIC_MODELS for name in MODEL_PARAMETERS[model]},
        ),
        "ssmmodelrecovery": (
            ("true_model", "fitted_model"),
            {(true, fitted) for true in MECHANISTIC_MODELS for fitted in MECHANISTIC_MODELS},
        ),
    }
    pooled: dict[str, list[pd.DataFrame]] = {name: [] for name in expected}
    inputs = [features_path]
    for repetition in range(repetitions):
        for name, (columns, keys) in expected.items():
            path = require_file(
                layout.behavior_analysis(f"{name}rep{repetition:03d}"),
                purpose=f"recovery repetition {repetition}",
            )
            table = load_table(path)
            observed = set(zip(*(table[column].astype(str) for column in columns)))
            labels = set(pd.to_numeric(table["repetition"], errors="coerce"))
            if len(table) != len(keys) or observed != keys or labels != {repetition}:
                raise ValueError(
                    f"{path.name} does not hold exactly one row per {'/'.join(columns)} "
                    f"of repetition {repetition}"
                )
            pooled[name].append(table)
            inputs.append(path)
    parameter = pd.concat(pooled["ssmparameterrecovery"], ignore_index=True)
    model = pd.concat(pooled["ssmmodelrecovery"], ignore_index=True)
    write = partial(
        _write, layout, inputs=inputs, subjects=subjects, excluded=excluded
    )
    outputs = [
        write("ssmparameterrecovery", parameter),
        write("ssmparameterrecoverystats", parameter_recovery_statistics(parameter)),
        write("ssmmodelrecovery", model),
        write("ssmmodelrecoverystats", model_recovery_confusion(model)),
    ]
    return WorkflowResult(
        stage="thura2012_recovery_aggregation",
        inputs=tuple(inputs),
        outputs=tuple(outputs),
        settings={
            "repetitions": repetitions,
            "expected_parameter_rows": int(len(parameter)),
            "expected_model_rows": int(len(model)),
            "models": list(MECHANISTIC_MODELS),
        },
    )


def run_robustness_stage(
    project: ProjectConfig,
    *,
    subject: str | None = None,
    configuration: str | None = None,
    n_jobs: int = 1,
) -> WorkflowResult:
    """Run the robustness grid with :data:`FIT_N_STARTS` starts per cell."""
    layout = DerivativeLayout(project.bids_root, task=project.task)
    if subject and configuration not in ROBUSTNESS_CONFIGURATIONS:
        raise ValueError(
            "subject-scoped robustness requires one of "
            f"{list(ROBUSTNESS_CONFIGURATIONS)}"
        )
    selected = [subject] if subject else None
    features, features_path, subjects, excluded = _selected_features(project, selected)
    requested = (configuration,) if configuration else None
    table = robustness_grid(
        features,
        n_jobs=n_jobs,
        n_starts=FIT_N_STARTS,
        configurations=requested,
    )
    if subject:
        name = "ssmrobustness" + (configuration or "all").replace("_", "")
        output_subject_level = True
    else:
        name = "ssmrobustness"
        output_subject_level = False
    if configuration is not None:
        fit_settings: FitSettings | None = robustness_settings(configuration)
        config_settings: Mapping[str, FitSettings] | None = None
    else:
        fit_settings = None
        config_settings = _robustness_configuration_settings()
    output = _write(
        layout,
        name,
        table,
        inputs=[features_path],
        subjects=subjects,
        excluded=excluded,
        subject_level=output_subject_level,
        settings=fit_settings,
        configuration_settings=config_settings,
    )
    return WorkflowResult(
        stage="thura2012_robustness",
        inputs=(features_path,),
        outputs=(output,),
        settings={
            "n_jobs": n_jobs,
            "n_starts": FIT_N_STARTS,
            "configurations": sorted(table["configuration"].unique()) if not table.empty else [],
            "subject": subject,
            "models": list(MECHANISTIC_MODELS),
        },
    )


def aggregate_robustness_stage(project: ProjectConfig) -> WorkflowResult:
    """Merge the subject × configuration robustness array outputs."""
    layout = DerivativeLayout(project.bids_root, task=project.task)
    _, features_path, subjects, excluded = _selected_features(project, None)
    tables = []
    paths_by_subject: dict[str, list[Path]] = {subject: [] for subject in subjects}
    inputs = [features_path]
    for subject in subjects:
        for configuration in ROBUSTNESS_CONFIGURATIONS:
            name = "ssmrobustness" + configuration.replace("_", "")
            path = layout.behavior_subject_analysis(subject, name)
            if not path.is_file():
                raise FileNotFoundError(f"missing robustness array output: {path}")
            table = load_table(path)
            if table.empty:
                raise ValueError(
                    f"empty robustness derivative for {subject} ({configuration}): {path}"
                )
            _validate_primary_fit_diagnostics(
                table,
                subject=f"{subject} ({configuration})",
                required_n_starts=FIT_N_STARTS,
            )
            if "subject" not in table:
                table.insert(0, "subject", subject)
            tables.append(table)
            paths_by_subject[subject].append(path)
            inputs.append(path)
    accepted_provenance = _validate_subject_provenance(
        paths_by_subject, require_commit=False
    )
    merged = pd.concat(tables, ignore_index=True)
    expected = (
        len(subjects) * len(ROBUSTNESS_CONFIGURATIONS) * 3
        * len(MECHANISTIC_MODELS)
    )
    if len(merged) != expected:
        raise ValueError(f"expected {expected} robustness rows, found {len(merged)}")
    if set(merged["configuration"]) != set(ROBUSTNESS_CONFIGURATIONS):
        raise ValueError("robustness configuration coverage is incomplete")
    if set(merged["model"]) != set(MECHANISTIC_MODELS):
        raise ValueError("robustness model coverage is incomplete")
    if set(merged["condition"]) != {"all", "fast", "slow"}:
        raise ValueError("robustness condition coverage is incomplete")
    write = partial(
        _write,
        layout,
        inputs=inputs,
        subjects=subjects,
        excluded=excluded,
        provenance=accepted_provenance,
        settings=None,
        configuration_settings=_robustness_configuration_settings(),
    )
    output = write("ssmrobustness", merged)
    stats_output = write("ssmrobustnessstats", robustness_statistics(merged))
    return WorkflowResult(
        stage="thura2012_robustness_aggregation",
        inputs=tuple(inputs),
        outputs=(output, stats_output),
        settings={
            "subjects": subjects,
            "n_rows": int(len(merged)),
            "models": list(MECHANISTIC_MODELS),
            "conditions": ["all", "fast", "slow"],
            "configurations": list(ROBUSTNESS_CONFIGURATIONS),
            **accepted_provenance,
        },
    )
