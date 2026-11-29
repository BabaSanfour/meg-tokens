"""Every fitted model and robustness configuration has its report label."""

from meg_tokens.behavior.analyses.sequential_sampling import (
    MECHANISTIC_MODELS,
    ROBUSTNESS_CONFIGURATIONS,
)
from meg_tokens.reports import style
from meg_tokens.reports.behavior import modeling


def test_every_model_and_configuration_is_labelled_and_coloured():
    assert set(style.MODEL_ORDER) == set(MECHANISTIC_MODELS)
    for mapping in (style.MODEL_COLORS, style.MODEL_LABELS, modeling._SHORT_MODEL_LABELS):
        assert set(mapping) == set(MECHANISTIC_MODELS)
    assert len(set(style.MODEL_COLORS.values())) == len(MECHANISTIC_MODELS)
    assert set(modeling._ROBUSTNESS_LABELS) == set(ROBUSTNESS_CONFIGURATIONS)
