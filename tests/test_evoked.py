import mne
import numpy as np
import pandas as pd

from meg_tokens.core.constants import TWELVE_CONDITION_QUERIES, TWELVE_CONDITIONS


def test_twelve_condition_queries_select_epochs_by_speed_class_side_and_eligibility():
    metadata = pd.DataFrame(
        {
            "condition": ["Fast", "Fast", "Slow", "Slow", "Fast", "Fast"],
            "trial_class_name": ["easy", "misleading", "ambiguous", "unclassified", "easy", "easy"],
            "choice_side": [1.0, 2.0, 1.0, 2.0, 2.0, 1.0],
            "primary_analysis_eligible": [True, True, True, True, True, False],
        }
    )
    info = mne.create_info(["M1"], 100.0, "mag")
    epochs = mne.EpochsArray(np.zeros((6, 1, 5)), info, metadata=metadata, verbose=False)
    selected = {k: epochs[q].selection.tolist() for k, q in TWELVE_CONDITION_QUERIES.items()}

    assert list(selected) == list(TWELVE_CONDITIONS) and len(TWELVE_CONDITIONS) == 12
    assert selected["fast-easy-right"] == [0]
    assert selected["fast-misleading-left"] == [1]
    assert selected["slow-ambiguous-right"] == [2]
    assert selected["fast-easy-left"] == [4]
    assert all(3 not in rows and 5 not in rows for rows in selected.values())
