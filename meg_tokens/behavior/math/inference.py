"""Pure group-level statistical inference for behavioral analyses."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from itertools import combinations
from typing import Any

import numpy as np
from scipy import stats


def _spread(values: np.ndarray) -> float:
    """Sample SD, returning 0.0 when all values agree within 10*eps*|mean|."""
    mean = float(np.mean(values))
    deviation = float(np.max(np.abs(values - mean)))
    if deviation == 0 or deviation < 10 * np.finfo(float).eps * abs(mean):
        return 0.0
    return float(np.std(values, ddof=1))


def confidence_interval(
    estimate: float,
    standard_error: float,
    df: float,
    coverage: float = 0.95,
) -> tuple[float, float]:
    """Two-sided t interval from an estimate, its standard error, and df."""
    if not all(np.isfinite([estimate, standard_error, df])) or df <= 0:
        return float("nan"), float("nan")
    half_width = float(stats.t.ppf(0.5 + coverage / 2, df)) * abs(float(standard_error))
    center = float(estimate)
    return center - half_width, center + half_width


def paired_subject_statistics(
    values_a,
    values_b,
) -> dict:
    """Summarize paired subject values (``values_a - values_b``) with a t-test,
    95% CI, equivalence bound, and Cohen's dz.
    """
    values_a = np.asarray(values_a, dtype=float)
    values_b = np.asarray(values_b, dtype=float)
    if values_a.shape != values_b.shape:
        raise ValueError("Paired values must have identical shapes")
    finite = np.isfinite(values_a) & np.isfinite(values_b)
    values_a = values_a[finite]
    values_b = values_b[finite]
    n_subjects = len(values_a)

    def mean_sem(values: np.ndarray) -> tuple[float, float]:
        if not len(values):
            return np.nan, np.nan
        mean = float(np.mean(values))
        sem = float(np.std(values, ddof=1) / np.sqrt(len(values))) if len(values) > 1 else np.nan
        return mean, sem

    mean_a, sem_a = mean_sem(values_a)
    mean_b, sem_b = mean_sem(values_b)
    t_stat = p_value = effect_size = np.nan
    sem_difference = np.nan
    ci95_low = ci95_high = np.nan
    bound = bound_dz = np.nan
    if n_subjects > 1:
        differences = values_a - values_b
        difference_sd = _spread(differences)
        if difference_sd > 0:
            result = stats.ttest_rel(values_a, values_b)
            t_stat = float(result.statistic)
            p_value = float(result.pvalue)
            effect_size = float(np.mean(differences) / difference_sd)
        sem_difference = difference_sd / np.sqrt(n_subjects)
        ci95_low, ci95_high = confidence_interval(
            float(np.mean(differences)), sem_difference, n_subjects - 1
        )
        equivalence = equivalence_bound(differences)
        bound = float(equivalence.get("equivalence_bound", np.nan))
        bound_dz = float(equivalence.get("equivalence_bound_dz", np.nan))

    return {
        "n_subjects": n_subjects,
        "mean_a": mean_a,
        "sem_a": sem_a,
        "mean_b": mean_b,
        "sem_b": sem_b,
        "mean_difference": mean_a - mean_b,
        "sem_difference": sem_difference,
        "ci95_low": ci95_low,
        "ci95_high": ci95_high,
        "equivalence_bound": bound,
        "equivalence_bound_dz": bound_dz,
        "equivalence_bound_coverage": 0.90,
        "t": t_stat,
        "p": p_value,
        "df": float(n_subjects - 1) if n_subjects > 1 else np.nan,
        "cohens_dz": effect_size,
    }


def one_sample_statistics(values: Sequence[float]) -> dict[str, float]:
    """Two-sided one-sample t-test against zero with 95% CI and Cohen's dz."""
    array = np.asarray(list(values), dtype=float)
    array = array[np.isfinite(array)]
    n_subjects = int(array.size)
    if n_subjects == 0:
        return {
            "n_subjects": 0,
            "mean": float("nan"),
            "sem": float("nan"),
            "t": float("nan"),
            "p": float("nan"),
            "df": float("nan"),
            "cohens_dz": float("nan"),
        }
    mean = float(np.mean(array))
    if n_subjects == 1:
        return {
            "n_subjects": 1,
            "mean": mean,
            "sem": float("nan"),
            "t": float("nan"),
            "p": float("nan"),
            "df": float("nan"),
            "cohens_dz": float("nan"),
        }
    standard_deviation = _spread(array)
    if standard_deviation > 0:
        result = stats.ttest_1samp(array, 0.0)
        t_stat, p_value = float(result.statistic), float(result.pvalue)
    else:
        t_stat = p_value = float("nan")
    standard_error = standard_deviation / np.sqrt(n_subjects)
    ci95_low, ci95_high = confidence_interval(mean, standard_error, n_subjects - 1)
    return {
        "n_subjects": n_subjects,
        "mean": mean,
        "sem": standard_error,
        "ci95_low": ci95_low,
        "ci95_high": ci95_high,
        "t": t_stat,
        "p": p_value,
        "df": float(n_subjects - 1),
        "cohens_dz": (mean / standard_deviation if standard_deviation > 0 else float("nan")),
    }


def equivalence_bound(values, coverage: float = 0.90) -> dict[str, float]:
    """Smallest symmetric TOST bound excluded at ``alpha = (1 - coverage) / 2``."""
    array = np.asarray(list(values), dtype=float)
    array = array[np.isfinite(array)]
    if array.size < 2:
        return {}
    statistics = one_sample_statistics(array)
    low, high = confidence_interval(
        statistics["mean"], statistics["sem"], statistics["df"], coverage=coverage
    )
    bound = max(abs(low), abs(high))
    deviation = _spread(array)
    return {
        "equivalence_bound": bound,
        "equivalence_bound_dz": bound / deviation if deviation > 0 else float("nan"),
        "equivalence_bound_coverage": coverage,
    }


def _effect_component(data: np.ndarray, kept_axes: tuple[int, ...]) -> np.ndarray:
    """Orthogonal inclusion-exclusion component of a balanced factorial array."""
    component = np.zeros_like(data)
    for size in range(len(kept_axes) + 1):
        for subset in combinations(kept_axes, size):
            averaged = data.mean(
                axis=tuple(axis for axis in range(data.ndim) if axis not in subset),
                keepdims=True,
            )
            component = component + ((-1) ** (len(kept_axes) - size)) * averaged
    return np.broadcast_to(component, data.shape)


def repeated_measures_anova(
    cells: np.ndarray,
    factor_levels: Sequence[int],
) -> list[dict]:
    """Fully within-subject factorial ANOVA with Greenhouse-Geisser correction.

    ``cells`` has shape ``(n_subjects, prod(factor_levels))`` in row-major
    factor order; subjects with any non-finite cell are excluded. Each effect
    is tested against its own effect-by-subject error term and returns both
    uncorrected ``p`` and Greenhouse-Geisser ``gg_epsilon`` / ``p_gg``.
    """
    matrix = np.asarray(cells, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("cells must be a (n_subjects, n_cells) matrix")
    levels = tuple(int(level) for level in factor_levels)
    if int(np.prod(levels)) != matrix.shape[1]:
        raise ValueError("factor_levels must describe every column of cells")
    complete = matrix[np.all(np.isfinite(matrix), axis=1)]
    n_subjects = complete.shape[0]
    if n_subjects < 2:
        raise ValueError("A repeated-measures ANOVA needs at least two complete subjects")

    n_factors = len(levels)
    data = complete.reshape((n_subjects, *levels))
    rows = []
    for size in range(1, n_factors + 1):
        for effect in combinations(range(n_factors), size):
            factor_axes = tuple(axis + 1 for axis in effect)
            ss_effect = float(np.sum(_effect_component(data, factor_axes) ** 2))
            error_component = _effect_component(data, (0, *factor_axes))
            ss_error = float(np.sum(error_component**2))
            df_effect = float(np.prod([levels[axis] - 1 for axis in effect]))
            df_error = df_effect * (n_subjects - 1)
            mean_square_error = ss_error / df_error if df_error > 0 else float("nan")
            f_statistic = (
                (ss_effect / df_effect) / mean_square_error
                if df_effect > 0 and mean_square_error > 0
                else float("nan")
            )
            p_value = (
                float(stats.f.sf(f_statistic, df_effect, df_error))
                if np.isfinite(f_statistic)
                else float("nan")
            )
            if df_effect == 1:
                gg_epsilon = 1.0
                p_gg = p_value
            elif df_effect > 1:
                other_axes = tuple(axis for axis in range(1, data.ndim) if axis not in factor_axes)
                reduced = error_component.mean(axis=other_axes) if other_axes else error_component
                m = reduced.reshape(n_subjects, -1)
                gram = m.T @ m
                tr = float(np.trace(gram))
                tr2 = float(np.sum(gram * gram))
                if tr > 0 and tr2 > 0:
                    gg_epsilon = float(
                        np.clip(
                            (tr * tr) / (df_effect * tr2),
                            1.0 / df_effect,
                            1.0,
                        )
                    )
                    p_gg = (
                        float(
                            stats.f.sf(
                                f_statistic,
                                gg_epsilon * df_effect,
                                gg_epsilon * df_error,
                            )
                        )
                        if np.isfinite(f_statistic)
                        else float("nan")
                    )
                else:
                    gg_epsilon = float("nan")
                    p_gg = float("nan")
            else:
                gg_epsilon = float("nan")
                p_gg = float("nan")
            rows.append(
                {
                    "effect": "x".join(f"factor{axis + 1}" for axis in effect),
                    "factors": tuple(effect),
                    "n_subjects": n_subjects,
                    "df_effect": df_effect,
                    "df_error": df_error,
                    "sum_squares_effect": ss_effect,
                    "sum_squares_error": ss_error,
                    "F": f_statistic,
                    "p": p_value,
                    "gg_epsilon": gg_epsilon,
                    "p_gg": p_gg,
                    "partial_eta_squared": (
                        ss_effect / (ss_effect + ss_error)
                        if (ss_effect + ss_error) > 0
                        else float("nan")
                    ),
                }
            )
    return rows


def departure_from_linearity(
    profiles: np.ndarray,
    positions: Sequence[float],
) -> dict[str, dict[str, float]]:
    """Test whether subject profiles bend away from a straight line.

    Returns ``"omnibus"`` (Hotelling's T² on the ``n_points - 2`` directions
    orthogonal to a line, avoiding a sphericity assumption) and ``"curvature"``
    (one-sample t-test on per-subject centred quadratic coefficients).
    """
    data = np.asarray(profiles, dtype=float)
    x = np.asarray(positions, dtype=float)
    if data.ndim != 2 or data.shape[1] != x.size:
        raise ValueError("profiles must be (n_subjects, n_points) matching positions")
    if x.size < 3:
        raise ValueError("at least three positions are needed to test curvature")
    if not np.all(np.isfinite(data)):
        raise ValueError("profiles must be complete")
    n_subjects, n_points = data.shape

    centred = x - x.mean()
    quadratic = np.column_stack([np.ones_like(centred), centred, centred**2])
    curvature = np.linalg.lstsq(quadratic, data.T, rcond=None)[0][2]

    basis, _ = np.linalg.qr(np.column_stack([np.ones_like(x), x]), mode="complete")
    projected = data @ basis[:, 2:]
    df_effect = n_points - 2
    df_error = n_subjects - df_effect
    omnibus = {
        "n_subjects": float(n_subjects),
        "df_effect": float(df_effect),
        "df_error": float(df_error),
        "T2": float("nan"),
        "F": float("nan"),
        "p": float("nan"),
    }
    if df_error >= 1:
        mean = projected.mean(axis=0)
        # atleast_2d: with three positions np.cov returns a scalar.
        covariance = np.atleast_2d(np.cov(projected, rowvar=False, ddof=1))
        t2 = float(n_subjects * mean @ np.linalg.solve(covariance, mean))
        f_value = t2 * df_error / (df_effect * (n_subjects - 1))
        omnibus.update(
            T2=t2,
            F=float(f_value),
            p=float(stats.f.sf(f_value, df_effect, df_error)),
        )
    return {"omnibus": omnibus, "curvature": one_sample_statistics(curvature)}


def bca_confidence_interval(
    values: Sequence[float] | np.ndarray,
    *,
    n_resamples: int = 10_000,
    coverage: float = 0.95,
    statistic: Callable[..., Any] = np.median,
    rng: np.random.Generator | None = None,
) -> tuple[float, float]:
    """Two-sided bias-corrected accelerated (BCa) bootstrap confidence interval."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size < 2:
        return float("nan"), float("nan")
    if _spread(arr) == 0.0:
        val = float(statistic(arr))
        return val, val
    result = stats.bootstrap(
        (arr,),
        statistic,
        confidence_level=coverage,
        n_resamples=n_resamples,
        method="BCa",
        rng=rng,
    )
    return float(result.confidence_interval.low), float(result.confidence_interval.high)


def wilcoxon_signed_rank_p(values: Sequence[float] | np.ndarray) -> float:
    """Two-sided Wilcoxon signed-rank p-value against zero."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size < 2 or not np.any(arr != 0.0):
        return float("nan")
    result = stats.wilcoxon(arr, zero_method="wilcox", alternative="two-sided")
    return float(result.pvalue)


def ols_slopes(x: np.ndarray, y: np.ndarray, *, min_n: int = 2) -> np.ndarray:
    """Vectorized OLS slope along the last axis over finite ``(x, y)`` pairs."""
    xa, ya = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    if xa.ndim == 0:
        raise ValueError("x and y must be at least 1D")
    if xa.shape[-1] == 0:
        return np.full(xa.shape[:-1], np.nan, dtype=float)
    fin = np.isfinite(xa) & np.isfinite(ya)
    n_fin = np.sum(fin, axis=-1, keepdims=True)
    denom = np.maximum(n_fin, 1)
    xs = np.where(fin, xa, 0.0)
    ys = np.where(fin, ya, 0.0)
    dx = np.where(fin, xs - np.sum(xs, axis=-1, keepdims=True) / denom, 0.0)
    dy = np.where(fin, ys - np.sum(ys, axis=-1, keepdims=True) / denom, 0.0)
    sxx = np.sum(dx * dx, axis=-1)
    sxy = np.sum(dx * dy, axis=-1)
    x_hi = np.max(np.where(fin, xs, -np.inf), axis=-1)
    x_lo = np.min(np.where(fin, xs, np.inf), axis=-1)
    ok = (n_fin[..., 0] >= min_n) & (x_hi > x_lo) & (sxx > 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(ok, sxy / sxx, np.nan)


def morey_within_sem(matrix: np.ndarray) -> np.ndarray:
    """Cousineau-Morey (2008) within-subject SEM across K columns of ``(n_subjects, K)``."""
    arr = np.asarray(matrix, dtype=float)
    if arr.ndim != 2:
        raise ValueError("matrix must be a 2D (n_subjects, n_conditions) array")
    _, k_bins = arr.shape
    complete = arr[np.all(np.isfinite(arr), axis=1)]
    if complete.shape[0] < 2 or k_bins < 2:
        return np.full(k_bins, np.nan, dtype=float)
    centred = complete - complete.mean(axis=1, keepdims=True) + float(complete.mean())
    factor = np.sqrt(k_bins / float(k_bins - 1))
    return np.std(centred, axis=0, ddof=1) / np.sqrt(complete.shape[0]) * factor


def subject_summary_row(
    values: Sequence[float] | np.ndarray,
    values_b: Sequence[float] | np.ndarray | None = None,
    *,
    mean_key: str = "mean_diff",
    sem_key: str | None = None,
    include_q_fdr: bool = True,
    include_wilcoxon: bool = False,
    include_n_positive: bool = False,
    include_equivalence: bool = False,
    bca_rng: np.random.Generator | None = None,
    bca_n_resamples: int = 10_000,
    bca_statistic: Callable[..., Any] = np.mean,
    after_n: Mapping[str, Any] | None = None,
    suffix: str = "",
) -> dict[str, Any]:
    """Build a flat subject-level summary row for one-sample or paired statistics."""
    a = np.asarray(values, dtype=float)
    if values_b is None:
        st = one_sample_statistics(a)
        mean_v = float(st["mean"])
        sem_v = float(st["sem"])
        diffs = a[np.isfinite(a)]
    else:
        b = np.asarray(values_b, dtype=float)
        st = paired_subject_statistics(a, b)
        mean_v = float(st["mean_difference"])
        sem_v = float(st["sem_difference"])
        finite = np.isfinite(a) & np.isfinite(b)
        diffs = a[finite] - b[finite]

    row: dict[str, Any] = {f"n_subjects{suffix}": int(st["n_subjects"])}
    if after_n:
        row.update(after_n)
    row[f"{mean_key}{suffix}"] = mean_v
    if sem_key is not None:
        row[f"{sem_key}{suffix}"] = sem_v
    row[f"ci95_low{suffix}"] = float(st.get("ci95_low", np.nan))
    row[f"ci95_high{suffix}"] = float(st.get("ci95_high", np.nan))
    if bca_rng is not None:
        bca_low, bca_high = bca_confidence_interval(
            diffs,
            n_resamples=bca_n_resamples,
            statistic=bca_statistic,
            rng=bca_rng,
        )
        row[f"bca_low{suffix}"] = bca_low
        row[f"bca_high{suffix}"] = bca_high
    row[f"t{suffix}"] = float(st["t"])
    row[f"p{suffix}"] = float(st["p"])
    if include_wilcoxon:
        row[f"p_wilcoxon{suffix}"] = wilcoxon_signed_rank_p(diffs)
    if include_q_fdr:
        row[f"q_fdr{suffix}"] = float("nan")
    row[f"cohens_dz{suffix}"] = float(st["cohens_dz"])
    if include_n_positive:
        row[f"n_positive{suffix}"] = int(np.sum(diffs > 0.0))
    if include_equivalence:
        row[f"equivalence_bound{suffix}"] = float(st.get("equivalence_bound", np.nan))
        row[f"equivalence_bound_dz{suffix}"] = float(st.get("equivalence_bound_dz", np.nan))
    return row


__all__ = [
    "bca_confidence_interval",
    "confidence_interval",
    "departure_from_linearity",
    "equivalence_bound",
    "morey_within_sem",
    "ols_slopes",
    "one_sample_statistics",
    "paired_subject_statistics",
    "repeated_measures_anova",
    "subject_summary_row",
    "wilcoxon_signed_rank_p",
]
