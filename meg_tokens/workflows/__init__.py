"""Filesystem-aware project workflows with lazy exports."""

from __future__ import annotations

from importlib import import_module


_EXPORTS = {
    "analyze_behavior": (
        "meg_tokens.workflows.behavior_analysis",
        "analyze_behavior",
    ),
    "analyze_behavior_characterization": (
        "meg_tokens.workflows.behavior_characterization",
        "analyze_behavior_characterization",
    ),
    "ingest_behavior": (
        "meg_tokens.workflows.behavior_ingest",
        "ingest_behavior",
    ),
    "ingest_subject_behavior": (
        "meg_tokens.workflows.behavior_ingest",
        "ingest_subject_behavior",
    ),
    "epoch_subjects": ("meg_tokens.workflows.preprocessing", "epoch_subjects"),
    "plan_raw_staging": ("meg_tokens.workflows.raw_staging", "plan_raw_staging"),
    "apply_raw_staging": ("meg_tokens.workflows.raw_staging", "apply_raw_staging"),
    "preprocess_run": ("meg_tokens.workflows.preprocessing", "preprocess_run"),
    "preprocess_subjects": ("meg_tokens.workflows.preprocessing", "preprocess_subjects"),
    "source_models": ("meg_tokens.workflows.sources", "source_models"),
    "source_operators": ("meg_tokens.workflows.sources", "source_operators"),
    "source_operator_subjects": ("meg_tokens.workflows.sources", "source_operator_subjects"),
    "sensor_spectra": ("meg_tokens.workflows.spectral", "sensor_spectra"),
    "band_choice": ("meg_tokens.workflows.spectral", "band_choice"),
    "build_trial_tables": ("meg_tokens.workflows.trial_tables", "build_trial_tables"),
    "fit_state_space_pca": ("meg_tokens.workflows.state_space", "fit_state_space_pca"),
    "compute_state_space_geometry": ("meg_tokens.workflows.geometry", "compute_state_space_geometry"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    try:
        module_name, attribute = _EXPORTS[name]
    except KeyError as error:
        raise AttributeError(name) from error
    value = getattr(import_module(module_name), attribute)
    globals()[name] = value
    return value
