"""Step 2: grand-average press-locked PCA and component replication checks via ``coco-pipe``."""

from __future__ import annotations

from coco_pipe.dim_reduction import (
    DimReduction,
    leave_one_out_stability,
    split_half_stability,
)
import numpy as np

from meg_tokens.core.constants import (
    LOO_MEDIAN_MIN,
    LOO_MIN_MIN,
    PCA_METHOD,
    PCA_N_COMPONENTS,
    PCA_PARAMS,
    SPLIT_HALF_N,
    SPLIT_HALF_SEED,
    TOP_K_COMPONENTS,
)


def fit_pca(
    means: np.ndarray, *, n_components: int | None = PCA_N_COMPONENTS
) -> tuple[DimReduction, dict[str, np.ndarray | float]]:
    """Fit grand-average PCA on ``means`` of shape ``(n_subjects, n_groups, n_times, n_regions)``."""
    design = means.mean(axis=0, dtype=np.float64).reshape(-1, means.shape[-1])
    k = None if n_components is None else min(n_components, *design.shape)
    reducer = DimReduction(PCA_METHOD, n_components=k, **PCA_PARAMS).fit(design)
    pca = reducer.reducer
    summary: dict[str, np.ndarray | float] = {
        "components": np.asarray(reducer.get_components(), dtype=np.float64),
        "mean": np.asarray(pca.model.mean_, dtype=np.float64),
        "explained_variance_ratio": np.asarray(pca.explained_variance_ratio_, dtype=np.float64),
        "explained_variance": np.asarray(pca.model.explained_variance_, dtype=np.float64),
        "participation_ratio": float(pca.participation_ratio_),
    }
    return reducer, summary


def pca_replication(
    means: np.ndarray,
    full_components: np.ndarray,
    *,
    top_k: int = TOP_K_COMPONENTS,
    loo_median_min: float = LOO_MEDIAN_MIN,
    loo_min_min: float = LOO_MIN_MIN,
    n_splits: int = SPLIT_HALF_N,
    seed: int = SPLIT_HALF_SEED,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Run leave-one-participant-out and split-half replication via ``coco-pipe``."""
    means64 = np.asarray(means, dtype=np.float64)
    n_subjects, _, _, n_regions = means64.shape
    if n_subjects < 3:
        raise ValueError(f"Leave-one-out stability requires >= 3 subjects, got {n_subjects}")
    n_components = full_components.shape[0]
    k = min(top_k, n_components)

    def _fit_components(design: np.ndarray) -> np.ndarray:
        return (
            DimReduction(PCA_METHOD, n_components=n_components, **PCA_PARAMS)
            .fit(design.reshape(-1, n_regions))
            .get_components()
        )

    loo = leave_one_out_stability(means64, _fit_components, full_components, n_reference=k)
    loo["passed"] = (loo["median_abs_cos"] >= loo_median_min) & (
        loo["min_abs_cos"] >= loo_min_min
    )

    if n_splits > 0 and n_subjects >= 4:
        sh = split_half_stability(
            means64,
            _fit_components,
            reference=full_components,
            n_splits=n_splits,
            n_reference=k,
            random_state=seed,
        )
    else:
        sh = {
            "splits": np.empty((0, n_subjects), dtype=np.int32),
            "abs_cosines": np.empty((0, k), dtype=np.float64),
            "matched_indices": np.empty((0, k, 2), dtype=np.int64),
            "rank_shifts": np.empty((0, k, 2), dtype=np.int64),
            "signs": np.empty((0, k), dtype=np.float64),
            "median_abs_cos": np.full(k, np.nan),
            "q05_abs_cos": np.full(k, np.nan),
            "min_abs_cos": np.full(k, np.nan),
        }
    return loo, sh


__all__ = ["fit_pca", "pca_replication"]
