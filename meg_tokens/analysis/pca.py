"""Step 2: grand-average PCA and component replication via ``coco-pipe``."""

from __future__ import annotations

from typing import Any

from coco_pipe.dim_reduction import DimReduction, split_half_stability
import numpy as np

from meg_tokens.core.constants import PCA_METHOD, PCA_PARAMS


def fit_pca(fit_means: np.ndarray, *, n_components: int) -> dict[str, Any]:
    """Fit grand-average PCA on ``fit_means`` ``(n_subjects, n_groups, n_times, n_regions)``."""
    design = fit_means.mean(axis=0).reshape(-1, fit_means.shape[-1])
    k = min(n_components, *design.shape)
    reducer = DimReduction(PCA_METHOD, n_components=k, **PCA_PARAMS).fit(design)
    pca = reducer.reducer
    return {
        "components": reducer.get_components(),
        "mean": pca.model.mean_,
        "explained_variance_ratio": pca.explained_variance_ratio_,
        "explained_variance": pca.model.explained_variance_,
        "participation_ratio": float(pca.participation_ratio_),
    }


def pca_replication(
    fit_means: np.ndarray,
    components: np.ndarray,
    *,
    top_k: int,
    n_splits: int,
    seed: int,
    split_half_median_min: float,
    split_half_q05_min: float,
) -> dict[str, Any]:
    """Run split-half replication of the leading ``top_k`` components via ``coco-pipe``."""
    n_regions = fit_means.shape[-1]
    k = min(top_k, components.shape[0])

    def _fit_components(design: np.ndarray) -> np.ndarray:
        return (
            DimReduction(PCA_METHOD, n_components=components.shape[0], **PCA_PARAMS)
            .fit(design.reshape(-1, n_regions))
            .get_components()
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
    return sh


__all__ = ["fit_pca", "pca_replication"]
