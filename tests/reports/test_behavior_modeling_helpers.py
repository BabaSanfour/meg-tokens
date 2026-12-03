"""Small helpers of the behaviour model figures."""

import numpy as np

from meg_tokens.reports.behavior.modeling import _ci_includes_zero


def test_a_recovery_correlation_is_italic_only_when_its_ci_contains_zero_or_is_missing():
    assert _ci_includes_zero(-0.1, 0.4)
    assert _ci_includes_zero(0.0, 0.6)
    assert not _ci_includes_zero(0.2, 0.9)
    assert not _ci_includes_zero(-0.8, -0.3)
    assert _ci_includes_zero(np.nan, 0.5)
    assert _ci_includes_zero(0.1, np.nan)
