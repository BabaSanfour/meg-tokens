"""Step 2: shared press-locked PCA, centred projections, and replication checks.

Delegates PCA fitting, full-spectrum participation ratio, reconstruction error,
and Hungarian component matching to ``coco-pipe``. Centred projection
(``project_centered``) is implemented locally so stored component and mean
arrays can be applied directly across worker processes while preserving
sample-level NaNs.
"""

from __future__ import annotations

import numpy as np
from coco_pipe.dim_reduction import DimReduction, match_components


def window_mask(times: np.ndarray, window: tuple[float, float] | None) -> np.ndarray:
    """Boolean mask of samples inside ``window`` (inclusive, with 1e-9 s tolerance)."""
    if window is None:
        return np.ones(times.size, dtype=bool)
    return (times >= window[0] - 1e-9) & (times <= window[1] + 1e-9)


def _fit_pca_design(
    design: np.ndarray, *, n_components: int | None = None
) -> DimReduction:
    """Fit exact covariance-eigendecomposition PCA on a 2D design matrix."""
    return DimReduction(
        "PCA", n_components=n_components, svd_solver="covariance_eigh"
    ).fit(design)


def fit_pca(
    means: np.ndarray,
    *,
    fit_matrix: str = "grandaverage",
    n_components: int | None = None,
) -> tuple[DimReduction, dict[str, np.ndarray | float]]:
    """Fit PCA on ``means`` of shape ``(n_subjects, n_groups, n_times, n_regions)``.

    - ``grandaverage`` (main): averages subjects at equal weight
      ``1 / n_subjects`` in float64, then fits ``DimReduction("PCA")``.
    - ``stacked`` (check): stacks every subject's group means at equal weight
      (identical grid per subject).
    """
    if means.ndim != 4:
        raise ValueError(f"Expected 4D array (subjects, groups, times, regions), got {means.shape}")
    if not np.all(np.isfinite(means)):
        raise ValueError("PCA fit matrix contains non-finite values")
    if fit_matrix == "grandaverage":
        design = means.mean(axis=0, dtype=np.float64).reshape(-1, means.shape[-1])
    elif fit_matrix == "stacked":
        design = np.asarray(means, dtype=np.float64).reshape(-1, means.shape[-1])
    else:
        raise ValueError(f"fit_matrix must be 'grandaverage' or 'stacked', got {fit_matrix!r}")

    reducer = _fit_pca_design(design, n_components=n_components)
    pca = reducer.reducer
    recon_per_subject = np.array(
        [
            float(
                pca.reconstruction_error(
                    np.asarray(subj, dtype=np.float64).reshape(-1, means.shape[-1])
                )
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


def project_centered(
    data: np.ndarray,
    components: np.ndarray,
    mean: np.ndarray,
) -> np.ndarray:
    """Project ``(..., n_regions)`` onto ``components``, centred by ``mean``.

    Any sample containing a non-finite value produces NaN across components at
    that sample without affecting finite samples. Output precision matches
    ``float32`` inputs and otherwise uses ``float64``.
    """
    arr = np.asarray(data)
    comp = np.asarray(components)
    mu = np.asarray(mean)
    if arr.shape[-1] != mu.shape[0] or comp.ndim != 2 or comp.shape[1] != mu.shape[0]:
        raise ValueError(
            f"Shape mismatch for centred projection: data {arr.shape}, "
            f"components {comp.shape}, mean {mu.shape}"
        )
    out_dtype = np.float32 if arr.dtype == np.float32 else np.float64
    lead_shape = arr.shape[:-1]
    flat = arr.reshape(-1, arr.shape[-1]).astype(out_dtype, copy=False)
    scores = (flat - mu.astype(out_dtype, copy=False)) @ comp.T.astype(out_dtype, copy=False)
    return scores.reshape(*lead_shape, comp.shape[0])


def projected_variance_explained(
    reducer: DimReduction, grand_average: np.ndarray
) -> dict[str, np.ndarray | float]:
    """Variance explained by each component of a shared basis on a projected lock.

    Computed relative to the fitted basis centre (``mean_``), matching
    ``BaseReducer.reconstruction_error``.
    """
    flat = np.asarray(grand_average, dtype=np.float64).reshape(-1, grand_average.shape[-1])
    components = np.asarray(reducer.get_components(), dtype=np.float64)
    mean = np.asarray(reducer.reducer.model.mean_, dtype=np.float64)
    valid = np.all(np.isfinite(flat), axis=1)
    if not np.any(valid):
        n_comp = components.shape[0]
        return {
            "component_variance_ratio": np.full(n_comp, np.nan, dtype=np.float64),
            "total_variance_ratio": float("nan"),
            "reconstruction_error": float("nan"),
        }
    flat = flat[valid]
    centered = flat - mean
    total_ss = float(np.sum(centered**2))
    if total_ss <= np.finfo(float).eps:
        n_comp = components.shape[0]
        return {
            "component_variance_ratio": np.zeros(n_comp, dtype=np.float64),
            "total_variance_ratio": 0.0,
            "reconstruction_error": 0.0,
        }
    scores = project_centered(flat, components, mean)
    comp_ss = np.sum(scores**2, axis=0)
    ratios = comp_ss / total_ss
    recon = float(reducer.reconstruction_error(flat))
    return {
        "component_variance_ratio": ratios,
        "total_variance_ratio": float(np.sum(ratios)),
        "reconstruction_error": recon,
    }


def loo_stability(
    means: np.ndarray,
    full_components: np.ndarray,
    *,
    fit_matrix: str = "grandaverage",
    top_k: int = 4,
    median_min: float = 0.90,
    min_min: float = 0.80,
) -> dict[str, np.ndarray]:
    """Leave-one-participant-out stability of the top-``top_k`` components.

    Matches each full component one-to-one against all refit components by
    absolute loading cosine (Hungarian matching) and records rank shifts.
    """
    n_subjects = means.shape[0]
    if n_subjects < 3:
        raise ValueError("LOO stability requires at least 3 participants")
    if fit_matrix not in ("grandaverage", "stacked"):
        raise ValueError(f"fit_matrix must be 'grandaverage' or 'stacked', got {fit_matrix!r}")
    k = min(top_k, full_components.shape[0])
    means64 = np.asarray(means, dtype=np.float64)
    total = means64.sum(axis=0)

    abs_cosines = np.empty((n_subjects, k), dtype=np.float64)
    matched_indices = np.empty((n_subjects, k), dtype=np.int32)
    rank_shifts = np.empty((n_subjects, k), dtype=np.int32)
    signs = np.empty((n_subjects, k), dtype=np.float64)

    for idx in range(n_subjects):
        if fit_matrix == "grandaverage":
            design = ((total - means64[idx]) / (n_subjects - 1)).reshape(-1, means.shape[-1])
        else:
            design = np.delete(means64, idx, axis=0).reshape(-1, means.shape[-1])
        refit = _fit_pca_design(design)
        matched = match_components(full_components, refit.get_components(), n_reference=k)
        abs_cosines[idx] = matched["abs_cosines"]
        matched_indices[idx] = matched["matched_indices"]
        rank_shifts[idx] = matched["rank_shifts"]
        signs[idx] = matched["signs"]

    median_cos = np.median(abs_cosines, axis=0)
    min_cos = np.min(abs_cosines, axis=0)
    passed = (median_cos >= median_min) & (min_cos >= min_min)
    return {
        "abs_cosines": abs_cosines,
        "matched_indices": matched_indices,
        "rank_shifts": rank_shifts,
        "signs": signs,
        "median_abs_cos": median_cos,
        "min_abs_cos": min_cos,
        "passed": passed,
    }


def split_half_replication(
    means: np.ndarray,
    *,
    fit_matrix: str = "grandaverage",
    top_k: int = 4,
    n_splits: int = 200,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Random half-versus-half participant replication.

    Splits participants into two disjoint halves (16 vs 16 for 32 participants),
    fits each half separately, and matches half A's top-``top_k`` components
    one-to-one against all of half B's components by absolute loading cosine.
    """
    n_subjects = means.shape[0]
    if n_subjects < 4:
        raise ValueError("Split-half replication requires at least 4 participants")
    if fit_matrix not in ("grandaverage", "stacked"):
        raise ValueError(f"fit_matrix must be 'grandaverage' or 'stacked', got {fit_matrix!r}")
    half = n_subjects // 2
    n_rows_half = (
        means.shape[1] * means.shape[2]
        if fit_matrix == "grandaverage"
        else half * means.shape[1] * means.shape[2]
    )
    k = min(top_k, n_rows_half, means.shape[-1])
    rng = np.random.default_rng(seed)
    means64 = np.asarray(means, dtype=np.float64)

    abs_cos = np.empty((n_splits, k), dtype=np.float64)
    matched_idx = np.empty((n_splits, k), dtype=np.int32)
    shifts = np.empty((n_splits, k), dtype=np.int32)
    splits = np.empty((n_splits, n_subjects), dtype=np.int32)

    for split_idx in range(n_splits):
        perm = rng.permutation(n_subjects)
        splits[split_idx] = perm
        if fit_matrix == "grandaverage":
            avg_a = means64[perm[:half]].mean(axis=0).reshape(-1, means.shape[-1])
            avg_b = means64[perm[half:]].mean(axis=0).reshape(-1, means.shape[-1])
        else:
            avg_a = means64[perm[:half]].reshape(-1, means.shape[-1])
            avg_b = means64[perm[half:]].reshape(-1, means.shape[-1])

        comp_a = _fit_pca_design(avg_a).get_components()
        comp_b = _fit_pca_design(avg_b).get_components()

        matched = match_components(comp_a, comp_b, n_reference=k)
        abs_cos[split_idx] = matched["abs_cosines"]
        matched_idx[split_idx] = matched["matched_indices"]
        shifts[split_idx] = matched["rank_shifts"]

    return {
        "splits": splits,
        "abs_cosines": abs_cos,
        "matched_indices": matched_idx,
        "rank_shifts": shifts,
        "median_abs_cos": np.median(abs_cos, axis=0) if n_splits else np.full(k, np.nan),
        "q05_abs_cos": np.quantile(abs_cos, 0.05, axis=0) if n_splits else np.full(k, np.nan),
        "min_abs_cos": np.min(abs_cos, axis=0) if n_splits else np.full(k, np.nan),
    }


__all__ = [
    "fit_pca",
    "loo_stability",
    "project_centered",
    "projected_variance_explained",
    "split_half_replication",
    "window_mask",
]
