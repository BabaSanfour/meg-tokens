"""Step 2: grand-average press-locked PCA and component replication checks via ``coco-pipe``."""

from __future__ import annotations

from coco_pipe.dim_reduction import DimReduction, component_stability
import numpy as np

from meg_tokens.core.constants import (
    LOO_MEDIAN_MIN,
    LOO_MIN_MIN,
    PCA_METHOD,
    PCA_PARAMS,
    SPLIT_HALF_N,
    SPLIT_HALF_SEED,
    TOP_K_COMPONENTS,
)


def window_mask(times: np.ndarray, window: tuple[float, float]) -> np.ndarray:
    """Boolean mask of samples inside ``window`` (inclusive, with 1e-9 s tolerance)."""
    return (times >= window[0] - 1e-9) & (times <= window[1] + 1e-9)


def fit_pca(
    means: np.ndarray, *, n_components: int | None = None
) -> tuple[DimReduction, dict[str, np.ndarray | float]]:
    """Fit grand-average PCA on ``means`` of shape ``(n_subjects, n_groups, n_times, n_regions)``."""
    if means.ndim != 4:
        raise ValueError(
            f"Expected 4D array (subjects, groups, times, regions), got {means.shape}"
        )
    if not np.all(np.isfinite(means)):
        raise ValueError("PCA fit matrix contains non-finite values")
    design = means.mean(axis=0, dtype=np.float64).reshape(-1, means.shape[-1])
    reducer = DimReduction(PCA_METHOD, n_components=n_components, **PCA_PARAMS).fit(design)
    pca = reducer.reducer
    recon_per_subject = np.array(
        [
            pca.reconstruction_error(
                np.asarray(subj, dtype=np.float64).reshape(-1, means.shape[-1])
            )
            for subj in means
        ],
        dtype=np.float64,
    )
    summary: dict[str, np.ndarray | float] = {
        "components": np.asarray(reducer.get_components(), dtype=np.float64),
        "mean": np.asarray(pca.model.mean_, dtype=np.float64),
        "explained_variance_ratio": np.asarray(pca.explained_variance_ratio_, dtype=np.float64),
        "explained_variance": np.asarray(pca.model.explained_variance_, dtype=np.float64),
        "participation_ratio": float(pca.participation_ratio_),
        "reconstruction_error": recon_per_subject,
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
    """Run leave-one-participant-out and split-half replication via ``component_stability``."""
    means64 = np.asarray(means, dtype=np.float64)
    n_subjects, _, _, n_regions = means64.shape
    if n_subjects < 3:
        raise ValueError(f"Leave-one-out stability requires >= 3 subjects, got {n_subjects}")
    k = min(top_k, full_components.shape[0])

    total = means64.sum(axis=0)
    loo_pairs = (
        (
            full_components,
            DimReduction(PCA_METHOD, n_components=None, **PCA_PARAMS)
            .fit(((total - means64[i]) / (n_subjects - 1)).reshape(-1, n_regions))
            .get_components(),
        )
        for i in range(n_subjects)
    )
    loo = component_stability(loo_pairs, n_reference=k)
    loo["passed"] = (loo["median_abs_cos"] >= loo_median_min) & (
        loo["min_abs_cos"] >= loo_min_min
    )

    if n_splits > 0 and n_subjects >= 4:
        half = n_subjects // 2
        rng = np.random.default_rng(seed)
        splits = np.array([rng.permutation(n_subjects) for _ in range(n_splits)], dtype=np.int32)
        sh_pairs = (
            (
                DimReduction(PCA_METHOD, n_components=None, **PCA_PARAMS)
                .fit(means64[perm[:half]].mean(axis=0).reshape(-1, n_regions))
                .get_components(),
                DimReduction(PCA_METHOD, n_components=None, **PCA_PARAMS)
                .fit(means64[perm[half:]].mean(axis=0).reshape(-1, n_regions))
                .get_components(),
            )
            for perm in splits
        )
        sh = component_stability(sh_pairs, n_reference=k)
        sh["splits"] = splits
    else:
        sh = {
            "splits": np.empty((0, n_subjects), dtype=np.int32),
            "abs_cosines": np.empty((0, k), dtype=np.float64),
            "matched_indices": np.empty((0, k), dtype=np.int64),
            "rank_shifts": np.empty((0, k), dtype=np.int64),
            "signs": np.empty((0, k), dtype=np.float64),
            "median_abs_cos": np.full(k, np.nan),
            "q05_abs_cos": np.full(k, np.nan),
            "min_abs_cos": np.full(k, np.nan),
        }
    return loo, sh


__all__ = ["fit_pca", "pca_replication", "window_mask"]
