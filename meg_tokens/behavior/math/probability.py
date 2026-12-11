"""Pure success-probability mathematics for the 15-token Tokens task.

Computes exact win probabilities, token-by-token probability profiles,
design-profile trial classifications, and token counts seen by decision time.
"""

from __future__ import annotations

from bisect import bisect_right
from math import comb, isclose, isfinite
from numbers import Integral
from typing import Final, Sequence


TOTAL_TOKENS: Final[int] = 15
WINNING_TOKENS: Final[int] = 8


def success_probability(
    target_tokens: int,
    other_tokens: int,
    remaining_tokens: int,
) -> float:
    """Exact probability that ``target`` finishes with at least 8 of 15 tokens.

    Exact binomial upper tail (Cisek et al. 2009, Eq. 5); kept as integer
    combinations rather than ``scipy.stats.binom.sf`` to avoid 1-ulp shifts.
    """
    counts = (target_tokens, other_tokens, remaining_tokens)
    if any(isinstance(value, bool) or not isinstance(value, Integral) for value in counts):
        raise TypeError("Token counts must be integers")
    if any(value < 0 for value in counts):
        raise ValueError("Token counts must be non-negative")
    if sum(counts) != TOTAL_TOKENS:
        raise ValueError(f"Token counts must sum to {TOTAL_TOKENS}")

    needed = max(0, WINNING_TOKENS - int(target_tokens))
    remaining = int(remaining_tokens)
    if needed > remaining:
        return 0.0
    favorable = sum(comb(remaining, value) for value in range(needed, remaining + 1))
    return favorable / (2**remaining)


def success_probability_profile(
    directions: Sequence[int],
    *,
    target: int,
) -> list[float]:
    """Target-referenced success probability after each observed token jump."""
    if target not in (1, 2):
        raise ValueError("target must be 1 or 2")
    if isinstance(directions, (str, bytes)):
        raise TypeError("directions must be a sequence of integer target ids")
    values = list(directions)
    if any(isinstance(value, bool) or not isinstance(value, Integral) for value in values):
        raise TypeError("directions must contain integer target ids")
    if any(int(value) not in (1, 2) for value in values):
        raise ValueError("directions must contain only target ids 1 and 2")
    if len(values) > TOTAL_TOKENS:
        raise ValueError(f"directions cannot contain more than {TOTAL_TOKENS} tokens")

    target_count = 0
    other_count = 0
    profile: list[float] = []
    for jump, direction in enumerate(values, start=1):
        if int(direction) == target:
            target_count += 1
        else:
            other_count += 1
        profile.append(
            success_probability(
                target_count,
                other_count,
                TOTAL_TOKENS - jump,
            )
        )
    return profile


def classify_design_profile(
    profile: Sequence[float],
    *,
    atol: float = 1e-6,
) -> tuple[int, str]:
    """Classify a 15-token correct-target design profile into (trial_class, rule).

    Returns ``1`` (easy), ``2`` (ambiguous), ``3`` (misleading), or ``0``
    (unclassified), paired with the matching rule identifier.
    """
    values = [float(value) for value in profile]
    if len(values) != TOTAL_TOKENS:
        raise ValueError(f"A design profile must contain exactly {TOTAL_TOKENS} SP values")
    if any(not isfinite(value) or not 0.0 <= value <= 1.0 for value in values):
        raise ValueError("Design probabilities must be finite and in [0, 1]")
    if not isfinite(float(atol)) or atol < 0:
        raise ValueError("atol must be a finite non-negative value")
    sp2, sp3, sp5, sp8, sp11 = (values[index] for index in (1, 2, 4, 7, 10))
    if sp2 > 0.60 and sp5 > 0.75 and sp8 > 0.75:
        return 1, "easy_sp2_sp5_sp8"
    if isclose(sp2, 0.50, rel_tol=0.0, abs_tol=atol) and 0.40 < sp3 < 0.65 and 0.35 < sp5 < 0.65:
        return 2, "ambiguous_sp2_sp3_sp5"
    if (
        isclose(sp2, 0.50, rel_tol=0.0, abs_tol=atol)
        and 0.38 < sp3 < 0.40
        and 0.35 < sp5 < 0.65
        and isclose(sp11, 1.0, rel_tol=0.0, abs_tol=atol)
    ):
        return 2, "ambiguous_sp11_boundary"
    if sp3 < 0.40:
        return 3, "misleading_sp3"
    return 0, "unclassified"


def tokens_seen_at_decision(
    token_times: Sequence[float],
    *,
    decision_time: float,
) -> int:
    """Count token jumps at or before ``decision_time``."""
    token_times = [float(value) for value in token_times]
    if not isfinite(float(decision_time)):
        raise ValueError("decision_time must be finite")
    if any(not isfinite(value) for value in token_times):
        raise ValueError("token_times must be finite")
    if any(right <= left for left, right in zip(token_times, token_times[1:])):
        raise ValueError("token_times must be strictly increasing")
    return bisect_right(token_times, decision_time)


def decisive_token_index(directions: Sequence[int]) -> int:
    """One-based jump index where either target first reaches ``WINNING_TOKENS``."""
    counts = {1: 0, 2: 0}
    for jump, direction in enumerate(directions, start=1):
        if isinstance(direction, bool) or int(direction) not in counts:
            raise ValueError("directions must contain only target ids 1 and 2")
        counts[int(direction)] += 1
        if counts[int(direction)] == WINNING_TOKENS:
            return jump
    raise ValueError(f"No target reached {WINNING_TOKENS} tokens")
