"""The cleaning stages leave their input untouched when asked to copy."""

import mne
import numpy as np

from meg_tokens.meg.preprocessing import HEAD_COILS, remove_head_movement


def _raw_with_coils(seed: int = 0) -> mne.io.RawArray:
    rng = np.random.default_rng(seed)
    n = 2000
    coils = rng.normal(size=(9, n)).cumsum(axis=1) * 1e-4
    mags = 1e-13 * rng.normal(size=(6, n)) + 1e-10 * rng.normal(size=(6, 9)) @ coils
    names = [f"MLC1{i}" for i in range(6)] + [f"{name}-4304" for name in HEAD_COILS]
    info = mne.create_info(names, 600.0, ["mag"] * 6 + ["misc"] * 9)
    return mne.io.RawArray(np.vstack([mags, coils]), info, verbose=False)


def test_head_movement_regression_with_copy_leaves_the_input_and_matches_the_in_place_result():
    raw = _raw_with_coils()
    original = raw.get_data().copy()
    copied, record = remove_head_movement(raw, copy=True)
    assert np.array_equal(raw.get_data(), original)
    in_place, _ = remove_head_movement(raw)
    assert np.allclose(copied.get_data(), in_place.get_data())
    assert record["variance_removed_median"] > 0.5
