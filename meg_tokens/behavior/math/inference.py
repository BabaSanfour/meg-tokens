"""Pure group-level statistical inference for behavioral analyses."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import combinations
from typing import Any
import warnings

from coco_pipe.utils import permute_labels_within_strata
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from meg_tokens.core import constants as const


def _column_sd(
    clean: np.ndarray, finite: np.ndarray, mean: np.ndarray, n: np.ndarray
) -> np.ndarray:
    """Column-wise sample SD: 0.0 if values agree within 10*eps*|mean|, NaN if n < 2."""
    centered = np.where(finite, clean - mean[None, :], 0.0)
    deviation = np.max(np.abs(centered), axis=0, initial=0.0)
    near_const = (deviation == 0.0) | (deviation < 10.0 * np.finfo(float).eps * np.abs(mean))
    with np.errstate(invalid="ignore", divide="ignore"):
        raw_sd = np.sqrt(np.sum(centered * centered, axis=0) / np.where(n > 1, n - 1.0, np.nan))
    return np.where(n > 1, np.where(near_const, 0.0, raw_sd), np.nan)


def _spread(values: np.ndarray) -> float:
    """Sample SD, returning 0.0 when all values agree within 10*eps*|mean|."""
    col = np.asarray(values, dtype=float).reshape(-1, 1)
    finite = np.isfinite(col)
    clean = np.where(finite, col, np.nan)
    n = finite.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.nansum(clean, axis=0) / np.where(n > 0, n, np.nan)
    return float(_column_sd(clean, finite, mean, n)[0])


def t_confidence_interval(values, coverage: float = 0.95) -> tuple[float, float]:
    """Student-t interval of the mean of ``values`` across participants.

    Non-finite values are dropped; NaN bounds with fewer than two values.
    """
    col = one_sample_array_statistics(
        np.asarray(values, dtype=float).reshape(-1, 1), coverage=coverage
    )
    return float(col["ci95_low"][0]), float(col["ci95_high"][0])


def within_participant_ci95(values) -> np.ndarray:
    """Half-width of the within-participant 95% confidence interval of each condition.

    Cousineau (2005) normalisation with the Morey (2008) correction. ``values`` has shape
    participants × conditions [× time]; the result has shape conditions [× time]. NaN cells are
    left out: each participant is centred on the mean of its finite conditions, and each
    condition counts its own participants.
    """
    array = np.asarray(values, dtype=float)
    n_conditions = array.shape[1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        grand_mean = np.nanmean(array, axis=(0, 1), keepdims=True)
        normalized = array - np.nanmean(array, axis=1, keepdims=True) + grand_mean
        n_subjects = np.sum(~np.isnan(normalized), axis=0)
        sd = np.nanstd(normalized, axis=0, ddof=1) * np.sqrt(n_conditions / (n_conditions - 1))
        standard_error = sd / np.sqrt(n_subjects)
        return stats.t.ppf(0.975, n_subjects - 1) * standard_error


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
    mean_a = float(np.mean(values_a)) if n_subjects else np.nan
    mean_b = float(np.mean(values_b)) if n_subjects else np.nan
    t_stat = p_value = effect_size = np.nan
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
        ci95_low, ci95_high = t_confidence_interval(differences)
        equivalence = equivalence_bound(differences)
        bound = float(equivalence.get("equivalence_bound", np.nan))
        bound_dz = float(equivalence.get("equivalence_bound_dz", np.nan))

    return {
        "n_subjects": n_subjects,
        "mean_a": mean_a,
        "mean_b": mean_b,
        "mean_difference": mean_a - mean_b,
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
    col = one_sample_array_statistics(np.asarray(list(values), dtype=float).reshape(-1, 1))
    return {
        key: (int(val[0]) if key == "n_subjects" else float(val[0])) for key, val in col.items()
    }


def one_sample_array_statistics(
    values: np.ndarray, *, coverage: float = 0.95
) -> dict[str, np.ndarray]:
    """Column-wise one-sample Student-t statistics across axis 0 of ``(n_subjects, n_units)``.

    Each column uses its own finite participants and applies the same spread rule as
    :func:`one_sample_statistics`: columns with ``n < 2`` have ``NaN`` for CI, ``t``,
    ``p``, ``df``, and ``cohens_dz``; constant or near-constant columns with ``n >= 2``
    have ``ci95_low == ci95_high == mean`` and ``NaN`` for ``t``, ``p``, and ``cohens_dz``.
    """
    arr = np.asarray(values, dtype=float)
    finite = np.isfinite(arr)
    clean = np.where(finite, arr, np.nan)
    n = finite.sum(axis=0).astype(int)
    has_two = n > 1
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.nansum(clean, axis=0) / np.where(n > 0, n, np.nan)
        sd = _column_sd(clean, finite, mean, n)
        df = np.where(has_two, n - 1.0, np.nan)
        positive_sd = sd > 0.0
        cohens_dz = np.where(positive_sd, mean / sd, np.nan)
    ci_low = np.where(has_two, mean, np.nan)
    ci_high = np.where(has_two, mean, np.nan)
    t_stat = np.full(arr.shape[1], np.nan, dtype=float)
    p_val = np.full(arr.shape[1], np.nan, dtype=float)
    if positive_sd.any():
        result = stats.ttest_1samp(clean[:, positive_sd], 0.0, axis=0, nan_policy="omit")
        ci = result.confidence_interval(coverage)
        t_stat[positive_sd] = np.asarray(result.statistic, dtype=float)
        p_val[positive_sd] = np.asarray(result.pvalue, dtype=float)
        ci_low[positive_sd] = np.asarray(ci.low, dtype=float)
        ci_high[positive_sd] = np.asarray(ci.high, dtype=float)
    return {
        "n_subjects": n,
        "mean": mean,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "t": t_stat,
        "p": p_val,
        "df": df,
        "cohens_dz": cohens_dz,
    }


def equivalence_bound(values, coverage: float = 0.90) -> dict[str, float]:
    """Smallest symmetric TOST bound excluded at ``alpha = (1 - coverage) / 2``."""
    array = np.asarray(list(values), dtype=float)
    array = array[np.isfinite(array)]
    if array.size < 2:
        return {}
    low, high = t_confidence_interval(array, coverage=coverage)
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


def subject_summary_row(
    values: Sequence[float] | np.ndarray,
    values_b: Sequence[float] | np.ndarray | None = None,
    *,
    mean_key: str = "mean_diff",
    include_q_fdr: bool = True,
    include_n_positive: bool = False,
    after_n: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a flat subject-level summary row for one-sample or paired statistics."""
    a = np.asarray(values, dtype=float)
    if values_b is None:
        st = one_sample_statistics(a)
        mean_v = float(st["mean"])
        diffs = a[np.isfinite(a)]
    else:
        b = np.asarray(values_b, dtype=float)
        st = paired_subject_statistics(a, b)
        mean_v = float(st["mean_difference"])
        finite = np.isfinite(a) & np.isfinite(b)
        diffs = a[finite] - b[finite]

    row: dict[str, Any] = {"n_subjects": int(st["n_subjects"])}
    if after_n:
        row.update(after_n)
    row[mean_key] = mean_v
    row["ci95_low"] = float(st["ci95_low"])
    row["ci95_high"] = float(st["ci95_high"])
    row["t"] = float(st["t"])
    row["p"] = float(st["p"])
    if include_q_fdr:
        row["q_fdr"] = float("nan")
    if include_n_positive:
        row["n_positive"] = int(np.sum(diffs > 0.0))
    return row


def group_adjusted_mean(values: np.ndarray, in_group: np.ndarray) -> dict[str, float]:
    """Mean of ``values`` adjusted for a two-group factor of the participants.

    Intercept, 95% interval, t and p of the least-squares fit of ``values`` on the group coded
    +1/2 (``in_group``) and -1/2. Non-finite values are dropped; ``NaN`` with fewer than two
    participants in either group.
    """
    finite = np.isfinite(values)
    kept, group = values[finite], in_group[finite]
    out = dict.fromkeys(("mean", "ci95_low", "ci95_high", "t", "p"), np.nan)
    if min(group.sum(), (~group).sum()) >= 2:
        fit = sm.OLS(kept, sm.add_constant(np.where(group, 0.5, -0.5))).fit()
        low, high = fit.conf_int()[0]
        estimates = (fit.params[0], low, high, fit.tvalues[0], fit.pvalues[0])
        out = dict(zip(out, map(float, estimates), strict=True))
    return {"n_subjects": kept.size, **out}


def ols_slope_summary(x: np.ndarray, y: np.ndarray, *, null_slope: float = 0.0) -> dict[str, float]:
    """OLS slope and intercept of ``y`` on ``x`` with 95% CIs and a ``null_slope`` test.

    Non-finite pairs are dropped; returns ``NaN`` estimates below three finite pairs or when
    ``x`` is constant.
    """
    x_arr = np.asarray(x, dtype=float).ravel()
    y_arr = np.asarray(y, dtype=float).ravel()
    finite = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_ok = x_arr[finite]
    y_ok = y_arr[finite]
    keys = (
        "slope",
        "intercept",
        "slope_ci95_low",
        "slope_ci95_high",
        "intercept_ci95_low",
        "intercept_ci95_high",
        "r_value",
        "t",
        "p",
    )
    out = dict.fromkeys(keys, np.nan)
    if x_ok.size >= 3 and np.ptp(x_ok) > 0.0:
        fit = sm.OLS(y_ok, sm.add_constant(x_ok)).fit()
        ci = fit.conf_int()
        test = fit.t_test(f"x1 = {float(null_slope)}")
        r_val = float(np.sign(fit.params[1]) * np.sqrt(max(float(fit.rsquared), 0.0)))
        estimates = (
            fit.params[1],
            fit.params[0],
            ci[1, 0],
            ci[1, 1],
            ci[0, 0],
            ci[0, 1],
            r_val,
            np.asarray(test.tvalue).item(),
            np.asarray(test.pvalue).item(),
        )
        out = dict(zip(out, map(float, estimates), strict=True))
    return {"n_subjects": int(x_ok.size), "null_slope": float(null_slope), **out}


def label_permutation_p(
    values: np.ndarray,
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    n_permutations: int,
    seed_seq: np.random.SeedSequence,
) -> np.ndarray:
    """Two-sided permutation p of the mean participant difference, for each column of ``values``.

    ``splits`` holds each participant's rows of the two labels. The statistic is the one-sample
    t across participants of the difference between label means; each permutation shuffles the
    labels of the rows within every participant (``permute_labels_within_strata``).
    """
    diffs = np.stack([values[a].mean(axis=0) - values[b].mean(axis=0) for a, b in splits])
    n_valid = np.isfinite(diffs).sum(axis=0)
    valid = n_valid >= 2
    if not valid.any():
        return np.full(values.shape[1], np.nan)
    rows = [np.r_[a, b] for a, b in splits]
    in_a = np.concatenate([np.arange(r.size) < len(a) for r, (a, _) in zip(rows, splits)])
    strata = np.repeat(np.arange(len(rows)), [r.size for r in rows])
    labels = permute_labels_within_strata(
        in_a,
        strata,
        random_state=np.random.default_rng(seed_seq.spawn(1)[0]),
        n_permutations=n_permutations,
    )
    total = np.zeros((n_permutations, values.shape[1]))
    squares = np.zeros_like(total)
    for i, (diff, row, (rows_a, rows_b)) in enumerate(zip(diffs, rows, splits)):
        drawn = labels[:, strata == i]
        weights = np.where(drawn, 1.0 / len(rows_a), -1.0 / len(rows_b))
        draws = weights @ np.where(np.isfinite(diff), values[row], 0.0)
        total += draws
        squares += draws * draws
    n = np.where(valid, n_valid, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = total / n
        variance = np.maximum((squares - n * mean**2) / (n - 1.0), 0.0)
        t_permuted = np.where(
            variance > 0, mean / np.sqrt(variance / n), np.where(mean == 0, 0.0, np.inf)
        )
        sd = np.full(values.shape[1], np.nan)
        sd[valid] = np.nanstd(diffs[:, valid], axis=0, ddof=1)
        t_observed = finite_mean(diffs, axis=0) / (sd / np.sqrt(n))
    hits = np.sum(np.abs(t_permuted) >= np.abs(t_observed), axis=0)
    return np.where(valid & np.isfinite(t_observed), (1.0 + hits) / (n_permutations + 1.0), np.nan)


def one_sample_summary(values, *, null: float = 0.0, coverage: float = 0.95) -> dict:
    """Mean, t-interval on the measured scale, and one-sample test against ``null``."""
    centred = np.asarray(values, dtype=float) - null
    statistics = one_sample_statistics(centred)
    low, high = t_confidence_interval(centred, coverage=coverage)
    return {
        "estimate": statistics["mean"] + null,
        "ci_low": low + null,
        "ci_high": high + null,
        "coverage": coverage,
        **{k: statistics[k] for k in ("n_subjects", "t", "p", "df", "cohens_dz")},
    }


def adjust_p(
    table: pd.DataFrame,
    family: Sequence[str] = (),
    unit: Sequence[str] = (),
    *,
    p_col: str = "p",
    q_col: str = "q_fdr",
    method: str = "fdr_bh",
) -> pd.DataFrame:
    """``table`` with ``q_col``: ``p_col`` adjusted across the tests of each ``family``.

    ``method`` is a :func:`statsmodels.stats.multitest.multipletests` name. Missing p-values are
    not counted and stay missing. Each row is one test, unless ``unit`` names the columns of a
    tested unit with several rows (the clusters of a component): the unit then counts once, with
    its smallest p, and ``passed`` marks the rows with both p and ``q_col`` below ``FDR_ALPHA``.
    """
    keys = [*family, *unit]
    p = table[p_col]
    if unit:
        smallest = table.groupby(keys, dropna=False)[p_col].transform("min")
        p = smallest.where(~table.duplicated(keys))
    p = p.dropna()
    groups = [table.loc[p.index, col] for col in family] or np.zeros(len(p))
    adjusted = p.groupby(groups, dropna=False).transform(
        lambda values: multipletests(values, method=method)[1]
    )
    out = table.assign(**{q_col: adjusted})
    if unit:
        out[q_col] = out.groupby(keys, dropna=False)[q_col].transform("max")
        out["passed"] = out[p_col].lt(const.FDR_ALPHA) & out[q_col].lt(const.FDR_ALPHA)
    return out


def finite_mean(values: np.ndarray, axis: int = 0) -> np.ndarray:
    """Mean along ``axis`` over finite entries, returning ``NaN`` on empty slices without warning."""
    arr = np.asarray(values, dtype=float)
    count = np.isfinite(arr).sum(axis=axis)
    return np.nansum(arr, axis=axis) / np.where(count > 0, count, np.nan)


def root_mean_square(traces: Sequence[np.ndarray], window: np.ndarray | None = None) -> np.ndarray:
    """Root mean square of each trace over ``window`` (all samples if ``None``): trials x traces."""
    cols = slice(None) if window is None else window
    return np.column_stack([np.sqrt(finite_mean(tr[:, cols] ** 2, axis=1)) for tr in traces])


def _solve_ols_slope(
    design: np.ndarray,
    predictors: np.ndarray,
    mask: np.ndarray,
    target: np.ndarray,
    *,
    min_grp: int = 0,
    cols: tuple[int, ...] = (0,),
    multi: bool = False,
) -> np.ndarray:
    """Return OLS slope(s) for predictor ``cols`` on ``target`` for rows in ``mask``."""
    out_shape = (len(cols), *target.shape[1:]) if multi else target.shape[1:]
    n_obs = int(mask.sum())
    design_sub = design[mask]
    if min_grp:
        n_zero = int((predictors[mask, 0] == 0).sum())
        n_one = int((predictors[mask, 0] == 1).sum())
        if min(n_zero, n_one) < min_grp:
            return np.full(out_shape, np.nan)
    if n_obs <= design_sub.shape[1] + 1:
        return np.full(out_shape, np.nan)
    rank_full = np.linalg.matrix_rank(design_sub)
    identifiable = [
        np.linalg.matrix_rank(np.delete(design_sub, col + 1, axis=1)) < rank_full for col in cols
    ]
    if not any(identifiable):
        return np.full(out_shape, np.nan)
    sol = np.linalg.lstsq(design_sub, target.reshape(n_obs, -1), rcond=None)[0]
    if not multi:
        return sol[cols[0] + 1].reshape(target.shape[1:])
    out = np.full(out_shape, np.nan)
    for idx, (col, ok) in enumerate(zip(cols, identifiable, strict=True)):
        if ok:
            out[idx] = sol[col + 1].reshape(target.shape[1:])
    return out


def ols_beta(
    y: np.ndarray,
    x: np.ndarray,
    *,
    min_grp: int = 0,
    column: int | Sequence[int] = 0,
) -> np.ndarray:
    """Fit OLS with intercept on ``y`` (2D or 3D) and return predictor slope(s) for ``column``.

    ``x`` may be ``(n,)`` or ``(n, p)`` (shared across time) or ``(n, T, p)`` (per sample).
    Passing a sequence for ``column`` prepends a coefficient axis of length ``len(column)``.
    """
    multi = not isinstance(column, (int, np.integer))
    cols = tuple(int(c) for c in column) if multi else (int(column),)
    stack_axis = 1 if multi else 0
    is_2d = y.ndim == 2
    y3 = y[:, None, :] if is_2d else y
    ones = np.ones(len(y3))
    if x.ndim == 3:
        rows = []
        for t_idx in range(y3.shape[1]):
            pred_t = x[:, t_idx, :]
            design_t = np.column_stack([ones, pred_t])
            mask = np.isfinite(pred_t).all(axis=1) & np.isfinite(y3[:, t_idx]).all(axis=1)
            rows.append(
                _solve_ols_slope(
                    design_t, pred_t, mask, y3[mask, t_idx], min_grp=min_grp, cols=cols, multi=multi
                )
            )
        out = np.stack(rows, axis=stack_axis)
        return (out[:, 0] if multi else out[0]) if is_2d else out
    predictors = x[:, None] if x.ndim == 1 else x
    x_ok = np.isfinite(predictors).all(axis=1)
    design = np.column_stack([ones, predictors])
    all_finite = x_ok & np.isfinite(y3).all(axis=(1, 2))
    if all_finite.sum() == x_ok.sum():
        out = _solve_ols_slope(
            design, predictors, all_finite, y3[all_finite], min_grp=min_grp, cols=cols, multi=multi
        )
    else:
        rows = []
        for t_idx in range(y3.shape[1]):
            mask = x_ok & np.isfinite(y3[:, t_idx]).all(axis=1)
            rows.append(
                _solve_ols_slope(
                    design,
                    predictors,
                    mask,
                    y3[mask, t_idx],
                    min_grp=min_grp,
                    cols=cols,
                    multi=multi,
                )
            )
        out = np.stack(rows, axis=stack_axis)
    return (out[:, 0] if multi else out[0]) if is_2d else out


__all__ = [
    "adjust_p",
    "departure_from_linearity",
    "equivalence_bound",
    "finite_mean",
    "group_adjusted_mean",
    "label_permutation_p",
    "ols_beta",
    "ols_slope_summary",
    "one_sample_array_statistics",
    "one_sample_statistics",
    "one_sample_summary",
    "paired_subject_statistics",
    "repeated_measures_anova",
    "root_mean_square",
    "subject_summary_row",
    "t_confidence_interval",
    "within_participant_ci95",
]
