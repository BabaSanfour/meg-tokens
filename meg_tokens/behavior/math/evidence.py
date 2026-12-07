"""Pure evidence mathematics for the Tokens task."""

from __future__ import annotations

from math import comb, log
from typing import Final, Sequence

import numpy as np

from meg_tokens.behavior.math.probability import TOTAL_TOKENS, WINNING_TOKENS


MAX_LOG_ODDS: Final[float] = log(255.0)
# Cisek, Puskas, and El-Murr (2009), Eq. 22: fixed per-token log likelihood
# ratio using P[Binomial(14, 0.5) >= 7] = 0.604736328125.
_FIRST_ORDER_SELECTED_EVENT_LIKELIHOOD: Final[float] = sum(
    comb(TOTAL_TOKENS - 1, selected_remaining)
    for selected_remaining in range(WINNING_TOKENS - 1, TOTAL_TOKENS)
) / (2 ** (TOTAL_TOKENS - 1))
_FIRST_ORDER_UNSELECTED_EVENT_LIKELIHOOD: Final[float] = (
    1.0 - _FIRST_ORDER_SELECTED_EVENT_LIKELIHOOD
)
FIRST_ORDER_TOKEN_LOG_LR: Final[float] = log(
    _FIRST_ORDER_SELECTED_EVENT_LIKELIHOOD
    / _FIRST_ORDER_UNSELECTED_EVENT_LIKELIHOOD
)


def token_lead_profile(
    directions: Sequence[int],
    *,
    target: int,
) -> list[int]:
    """Running token-count difference (target minus other) after each jump."""
    if target not in (1, 2):
        raise ValueError("target must be 1 or 2")
    if isinstance(directions, (str, bytes)):
        raise TypeError("directions must be a sequence of integer target ids")
    values = list(directions)
    if any(not isinstance(value, (int, np.integer)) for value in values):
        raise TypeError("directions must contain integer target ids")
    if any(int(value) not in (1, 2) for value in values):
        raise ValueError("directions must contain only target ids 1 and 2")

    lead = 0
    profile = []
    for direction in values:
        lead += 1 if int(direction) == target else -1
        profile.append(lead)
    return profile


def log_posterior_odds(probability: float) -> tuple[float, bool]:
    """Natural-log odds ``log(p / (1 - p))`` clipped to ``[-log(255), log(255)]``.

    Returns ``(log_odds, saturated)``. Kept as own arithmetic rather than
    ``scipy.special.logit`` to avoid 1-ulp differences.
    """
    value = float(probability)
    if not 0.0 <= value <= 1.0:
        raise ValueError("probability must be in [0, 1]")
    if value <= 0.0:
        return -MAX_LOG_ODDS, True
    if value >= 1.0:
        return MAX_LOG_ODDS, True
    odds = log(value / (1.0 - value))
    if abs(odds) >= MAX_LOG_ODDS:
        return float(np.sign(odds) * MAX_LOG_ODDS), True
    return odds, False


def evidence_after_tokens(
    profile: Sequence[float],
    n_tokens: int,
    *,
    prior: float,
) -> float:
    """Return evidence after ``n_tokens`` jumps, or ``prior`` when ``n_tokens == 0``."""
    if not isinstance(n_tokens, (int, np.integer)):
        raise TypeError("n_tokens must be an integer")
    if n_tokens < 0:
        raise ValueError("n_tokens must be non-negative")
    if n_tokens == 0:
        return float(prior)
    if n_tokens > len(profile):
        raise ValueError("n_tokens cannot exceed the evidence profile length")
    return float(profile[n_tokens - 1])
