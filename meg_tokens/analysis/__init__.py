"""State-space group analysis operations with lazy public exports."""

from __future__ import annotations

from importlib import import_module


_EXPORTS = {
    "build_condition_groups": ("meg_tokens.analysis.trials", "build_condition_groups"),
    "join_trial_table": ("meg_tokens.analysis.trials", "join_trial_table"),
    "trial_latent_time_courses": ("meg_tokens.analysis.trials", "trial_latent_time_courses"),
    "fit_pca": ("meg_tokens.analysis.pca", "fit_pca"),
    "project_centered": ("meg_tokens.analysis.pca", "project_centered"),
    "loo_stability": ("meg_tokens.analysis.pca", "loo_stability"),
    "split_half_replication": ("meg_tokens.analysis.pca", "split_half_replication"),
    "compute_band_geometry": ("meg_tokens.analysis.geometry", "compute_band_geometry"),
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
