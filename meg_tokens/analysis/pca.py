"""Step 2: grand-average PCA and component replication via ``coco-pipe``."""

from __future__ import annotations

from typing import Any

from coco_pipe.dim_reduction import (
    DimReduction,
    leave_one_out_stability,
    split_half_stability,
)
import numpy as np

from meg_tokens.core.constants import PCA_METHOD, PCA_PARAMS


def fit_pca(fit_means: np.ndarray, *, n_components: int) -> dict[str, Any]:
    """Fit grand-average PCA on ``fit_means`` ``(n_subjects, n_groups, n_times, n_regions)``."""
    design = fit_means.mean(axis=0, dtype=np.float64).reshape(-1, fit_means.shape[-1])
    k = min(n_components, *design.shape)
    reducer = DimReduction(PCA_METHOD, n_components=k, **PCA_PARAMS).fit(design)
    pca = reducer.reducer
    return {
        "components": np.asarray(reducer.get_components(), dtype=np.float64),
        "mean": np.asarray(pca.model.mean_, dtype=np.float64),
        "explained_variance_ratio": np.asarray(pca.explained_variance_ratio_, dtype=np.float64),
        "explained_variance": np.asarray(pca.model.explained_variance_, dtype=np.float64),
        "participation_ratio": float(pca.participation_ratio_),
    }


def pca_replication(
    fit_means: np.ndarray,
    components: np.ndarray,
    *,
    n_components: int,
    top_k: int,
    loo_median_min: float,
    loo_min_min: float,
    n_splits: int,
    seed: int,
    split_half_median_min: float,
    split_half_q05_min: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run leave-one-participant-out and split-half replication via ``coco-pipe``."""
    n_regions = fit_means.shape[-1]
    k = min(top_k, components.shape[0])

    def _fit_components(design: np.ndarray) -> np.ndarray:
        flat = design.reshape(-1, n_regions)
        n_fit = min(n_components, *flat.shape)
        return (
            DimReduction(PCA_METHOD, n_components=n_fit, **PCA_PARAMS)
            .fit(flat)
            .get_components()
        )

    loo = leave_one_out_stability(fit_means, _fit_components, components, n_reference=k)
    loo["passed"] = (loo["median_abs_cos"] >= loo_median_min) & (
        loo["min_abs_cos"] >= loo_min_min
    )
    sh = split_half_stability(
        fit_means,
        _fit_components,
        reference=components,
        n_splits=n_splits,
        n_reference=k,
        random_state=seed,
    )
    sh["passed"] = (sh["median_abs_cos"] >= split_half_median_min) & (
        sh["q05_abs_cos"] >= split_half_q05_min
    )
    return loo, sh


__all__ = ["fit_pca", "pca_replication"]
