"""Per-subject regression estimators used by the behavioral analyses.

These functions take a numeric design matrix and response vector and know
nothing about trials, conditions or DataFrame columns.
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit


def _penalized_log_likelihood(design: np.ndarray, response: np.ndarray, beta: np.ndarray) -> float:
    linear = design @ beta
    log_likelihood = float(np.sum(response * linear - np.logaddexp(0.0, linear)))
    probability = expit(linear)
    weight = probability * (1.0 - probability)
    information = design.T @ (design * weight[:, None])
    sign, log_determinant = np.linalg.slogdet(information)
    if sign <= 0:
        return float("-inf")
    return log_likelihood + 0.5 * float(log_determinant)


def firth_logistic(
    design,
    response,
    *,
    max_iter: int = 200,
    tol: float = 1e-8,
    max_step: float = 5.0,
    stall_tol: float = 1e-4,
) -> dict[str, object]:
    """Logistic regression with Firth's bias-reducing penalty.

    Maximises the log-likelihood plus half the log-determinant of the Fisher
    information (Firth 1993; Heinze & Schemper 2002). Unlike maximum
    likelihood, the estimate stays finite when some combination of predictors
    determines the response on part of the trials (quasi-complete or complete
    separation), and it removes the first-order small-sample bias of the
    maximum-likelihood estimate.

    The solver is Newton-Raphson on the modified score
    ``X'(y - p + h(0.5 - p))``, where ``h`` is the diagonal of the weighted hat
    matrix, with each step capped at ``max_step`` in every coordinate and
    halved until the penalized log-likelihood does not decrease. The fit has
    converged when the largest step coordinate falls below ``tol``, or when it
    has stopped shrinking (at least 90% of the previous step) while below
    ``stall_tol`` and the penalized log-likelihood changes by less than
    1e-10: with near-certain predictions on some trials, floating-point
    precision can hold the step at that size although the estimate no longer
    moves.

    Parameters
    ----------
    design
        ``(n_observations, n_parameters)`` full-rank design matrix, including
        an intercept column when one is wanted.
    response
        Binary response of length ``n_observations`` (0 or 1).
    max_iter, tol, max_step, stall_tol
        Iteration limit, convergence tolerance on the largest coordinate of the
        Newton step, the per-coordinate step cap, and the step tolerance that
        applies once the penalized log-likelihood has stopped changing.

    Returns
    -------
    dict
        ``params`` (array of length ``n_parameters``), ``converged`` (bool),
        ``n_iter`` and ``penalized_log_likelihood``.

    Raises
    ------
    ValueError
        If the shapes disagree, the response is not binary or the design is
        not full column rank.
    """
    x = np.asarray(design, dtype=float)
    y = np.asarray(response, dtype=float)
    if x.ndim != 2 or y.ndim != 1 or x.shape[0] != y.size:
        raise ValueError("design must be (n, k) and response length n")
    if not np.all(np.isin(y, (0.0, 1.0))):
        raise ValueError("response must be 0 or 1")
    if np.linalg.matrix_rank(x) < x.shape[1]:
        raise ValueError("design must have full column rank")

    beta = np.zeros(x.shape[1])
    current = _penalized_log_likelihood(x, y, beta)
    converged = False
    iteration = 0
    previous_size = float("inf")
    for iteration in range(1, max_iter + 1):
        probability = expit(x @ beta)
        weight = probability * (1.0 - probability)
        information = x.T @ (x * weight[:, None])
        covariance = np.linalg.inv(information)
        leverage = weight * np.einsum("ij,jk,ik->i", x, covariance, x)
        score = x.T @ (y - probability + leverage * (0.5 - probability))
        step = covariance @ score
        largest = float(np.max(np.abs(step)))
        if largest > max_step:
            step *= max_step / largest
        candidate_value = _penalized_log_likelihood(x, y, beta + step)
        halvings = 0
        while candidate_value < current - 1e-12 and halvings < 30:
            step /= 2.0
            candidate_value = _penalized_log_likelihood(x, y, beta + step)
            halvings += 1
        beta = beta + step
        change = abs(candidate_value - current)
        current = candidate_value
        size = float(np.max(np.abs(step)))
        stalled = (
            halvings == 0
            and size < stall_tol
            and size >= 0.9 * previous_size
            and change < 1e-10
        )
        # A step shrunk by the line search can fall below ``tol`` far from the
        # optimum, so only a full Newton step counts as convergence.
        if (size < tol and halvings == 0) or stalled:
            converged = True
            break
        previous_size = size
    return {
        "params": beta,
        "converged": converged,
        "n_iter": iteration,
        "penalized_log_likelihood": current,
    }
