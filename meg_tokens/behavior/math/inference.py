"""Pure group-level statistical inference for behavioral analyses."""

from __future__ import annotations

from itertools import combinations
from typing import Sequence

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
        sem = (
            float(np.std(values, ddof=1) / np.sqrt(len(values)))
            if len(values) > 1 else np.nan
        )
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
        "cohens_dz": (
            mean / standard_deviation
            if standard_deviation > 0
            else float("nan")
        ),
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


def subject_bootstrap(
    statistic,
    n_subjects: int,
    *,
    n_resamples: int = 20000,
    seed: int = 0,
    coverage: float = 0.95,
    bound_coverage: float = 0.90,
) -> dict[str, float]:
    """Subject-level percentile bootstrap for non-mean statistics.

    ``statistic`` receives an integer index array whose last axis has length
    ``n_subjects`` and reduces over that axis. ``p`` uses the +1 finite-sample
    correction so ``p >= 2 / (n_resamples + 1)``.
    """
    if n_subjects < 2:
        return {
            "n_subjects": int(max(n_subjects, 0)),
            "estimate": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "coverage": coverage,
            "p": float("nan"),
            "equivalence_bound": float("nan"),
            "equivalence_bound_coverage": bound_coverage,
            "n_resamples": int(n_resamples),
            "bootstrap_seed": int(seed),
        }
    estimate = float(np.asarray(statistic(np.arange(n_subjects))).reshape(()))
    generator = np.random.default_rng(seed)
    indices = generator.integers(0, n_subjects, size=(n_resamples, n_subjects))
    replicates = np.asarray(statistic(indices), dtype=float).ravel()
    replicates = replicates[np.isfinite(replicates)]
    if replicates.size < 2:
        return {
            "n_subjects": int(n_subjects),
            "estimate": estimate,
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "coverage": coverage,
            "p": float("nan"),
            "equivalence_bound": float("nan"),
            "equivalence_bound_coverage": bound_coverage,
            "n_resamples": int(n_resamples),
            "bootstrap_seed": int(seed),
        }
    low, high = _percentile_interval(replicates, coverage)
    bound_low, bound_high = _percentile_interval(replicates, bound_coverage)
    total = replicates.size + 1
    below = (float(np.sum(replicates <= 0.0)) + 1.0) / total
    above = (float(np.sum(replicates >= 0.0)) + 1.0) / total
    return {
        "n_subjects": int(n_subjects),
        "estimate": estimate,
        "ci_low": low,
        "ci_high": high,
        "coverage": coverage,
        "p": min(1.0, 2.0 * min(below, above)),
        "equivalence_bound": max(abs(bound_low), abs(bound_high)),
        "equivalence_bound_coverage": bound_coverage,
        "n_resamples": int(replicates.size),
        "bootstrap_seed": int(seed),
    }


def _percentile_interval(
    replicates: np.ndarray, coverage: float
) -> tuple[float, float]:
    """Two-sided percentile interval of a bootstrap distribution."""
    tail = (1.0 - coverage) / 2.0
    low, high = np.percentile(replicates, [100.0 * tail, 100.0 * (1.0 - tail)])
    return float(low), float(high)


def _effect_component(data: np.ndarray, kept_axes: tuple[int, ...]) -> np.ndarray:
    """Orthogonal inclusion-exclusion component of a balanced factorial array."""
    component = np.zeros_like(data)
    for size in range(len(kept_axes) + 1):
        for subset in combinations(kept_axes, size):
            averaged = data.mean(
                axis=tuple(
                    axis for axis in range(data.ndim) if axis not in subset
                ),
                keepdims=True,
            )
            component = component + (
                (-1) ** (len(kept_axes) - size)
            ) * averaged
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
        raise ValueError(
            "A repeated-measures ANOVA needs at least two complete subjects"
        )

    n_factors = len(levels)
    data = complete.reshape((n_subjects, *levels))
    rows = []
    for size in range(1, n_factors + 1):
        for effect in combinations(range(n_factors), size):
            factor_axes = tuple(axis + 1 for axis in effect)
            ss_effect = float(
                np.sum(_effect_component(data, factor_axes) ** 2)
            )
            error_component = _effect_component(data, (0, *factor_axes))
            ss_error = float(np.sum(error_component ** 2))
            df_effect = float(
                np.prod([levels[axis] - 1 for axis in effect])
            )
            df_error = df_effect * (n_subjects - 1)
            mean_square_error = (
                ss_error / df_error if df_error > 0 else float("nan")
            )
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
                other_axes = tuple(
                    axis
                    for axis in range(1, data.ndim)
                    if axis not in factor_axes
                )
                reduced = (
                    error_component.mean(axis=other_axes)
                    if other_axes
                    else error_component
                )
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
                    "effect": "x".join(
                        f"factor{axis + 1}" for axis in effect
                    ),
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
        "n_subjects": float(n_subjects), "df_effect": float(df_effect),
        "df_error": float(df_error), "T2": float("nan"), "F": float("nan"),
        "p": float("nan"),
    }
    if df_error >= 1:
        mean = projected.mean(axis=0)
        # atleast_2d: with three positions np.cov returns a scalar.
        covariance = np.atleast_2d(np.cov(projected, rowvar=False, ddof=1))
        t2 = float(n_subjects * mean @ np.linalg.solve(covariance, mean))
        f_value = t2 * df_error / (df_effect * (n_subjects - 1))
        omnibus.update(
            T2=t2, F=float(f_value),
            p=float(stats.f.sf(f_value, df_effect, df_error)),
        )
    return {"omnibus": omnibus, "curvature": one_sample_statistics(curvature)}
