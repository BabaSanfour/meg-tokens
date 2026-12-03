"""Model recovery counts used by the report (Section 4 text and F25)."""

import pandas as pd

from meg_tokens.reports.behavior.modeling import recovery_by_question


def _cells(true_model: str, selected: dict[str, int]) -> list[dict[str, object]]:
    total = sum(selected.values())
    return [
        {"true_model": true_model, "selected_model": model, "n_selected": n,
         "n_repetitions": total, "selection_rate": n / total}
        for model, n in selected.items()
    ]


def test_each_question_counts_the_datasets_it_gets_right():
    stats = pd.DataFrame(
        _cells("additive_urgency", {"additive_urgency": 5, "additive_urgency_logodds": 5,
                                    "urgency": 2})
        + _cells("filtered_fixed_logodds", {"filtered_fixed_logodds": 11, "additive_urgency": 1})
    )
    counts = recovery_by_question(stats).set_index("true_model")
    columns = list(counts.columns)
    threshold, evidence, rule = columns[1], columns[2], columns[3]

    # Additive urgency: every choice falls with time; the input is right only
    # when a token-lead model is chosen; the rule only when additive is chosen.
    assert counts.loc["additive_urgency", threshold] == 12
    assert counts.loc["additive_urgency", evidence] == 7
    assert counts.loc["additive_urgency", rule] == 10
    # A fixed threshold taken for an urgency model gets the threshold's course
    # and the evidence input wrong at once.
    assert counts.loc["filtered_fixed_logodds", threshold] == 11
    assert counts.loc["filtered_fixed_logodds", evidence] == 11
    assert counts.loc["filtered_fixed_logodds", rule] == 11
    assert set(counts["n_repetitions"]) == {12}


def test_recovery_counts_keep_every_fitted_model_as_a_column():
    from meg_tokens.reports.behavior.modeling import recovery_counts, report_model_name

    stats = pd.DataFrame(
        _cells("additive_urgency", {"additive_urgency": 5, "additive_urgency_logodds": 5,
                                    "urgency": 2})
        + _cells("ddm_variability", {"ddm": 12})
    )
    counts = recovery_counts(stats)
    assert list(counts.index) == ["additive_urgency", "ddm_variability"]
    assert counts.shape[1] == 14
    assert counts.loc["additive_urgency"].sum() == 12
    assert counts.loc["ddm_variability", "ddm_variability"] == 0
    assert report_model_name("additive_urgency_logodds") == "Additive urgency, log odds"
    assert report_model_name("ddm") == "DDM, token lead"
    assert report_model_name("urgency_variability") == "Urgency with variability"
