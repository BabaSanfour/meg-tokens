"""Tests for meg_tokens.meg.deep (the parts that need no recording)."""

import numpy as np

from meg_tokens.meg.deep import crosstalk_energy, region_shares, source_power, window_covariance


def test_window_covariance_is_the_mean_epoch_covariance_after_removing_each_epochs_mean():
    rng = np.random.default_rng(0)
    data = rng.normal(size=(4, 3, 50)) + 10.0
    expected = np.mean([np.cov(epoch, bias=True) for epoch in data], axis=0)
    assert np.allclose(window_covariance(data), expected)


def test_source_power_is_the_filter_output_variance():
    rng = np.random.default_rng(1)
    data = rng.normal(size=(3, 2000))
    weights = rng.normal(size=(5, 3))
    cov = data @ data.T / data.shape[1]
    assert np.allclose(source_power(weights, cov), np.mean((weights @ data) ** 2, axis=1))


def test_region_shares_split_crosstalk_between_own_region_cortex_and_other_deep_regions():
    # Two sources' filters, four true sources (cortex, cortex, region 0, region 1), three gain columns each.
    gain = np.zeros((2, 12))
    gain[0, 0:3] = [1, 0, 0]     # cortex source 0 seen by sensor 0
    gain[1, 6:9] = [0, 2, 0]     # region-0 source seen by sensor 1
    gain[1, 9:12] = [0, 0, 1]    # region-1 source seen by sensor 1
    weights = np.array([[1.0, 1.0]])
    energy = crosstalk_energy(weights, gain)
    assert np.allclose(energy, [1, 0, 4, 1])
    shares = region_shares(energy, np.array([-1, -1, 0, 1]), own=0)
    assert shares == {"own": round(4 / 6, 4), "cortex": round(1 / 6, 4), "other_deep": round(1 / 6, 4)}


def test_real_part_drops_rounding_error_and_refuses_a_real_imaginary_part():
    import pytest
    from meg_tokens.meg.deep import real_part

    values, ratio = real_part(np.array([1.0 + 1e-12j, -2.0]))
    assert np.allclose(values, [1.0, -2.0]) and ratio < 1e-11
    with pytest.raises(ValueError):
        real_part(np.array([1.0 + 0.1j]))


def test_overcorrection_is_zero_change_for_the_identity_and_measures_a_removed_direction():
    from meg_tokens.meg.deep import overcorrection

    rng = np.random.default_rng(4)
    gain = rng.normal(size=(6, 9))  # three sources
    same = overcorrection(np.eye(6), gain)
    assert np.allclose(same["amplitude_change"], 0) and np.allclose(same["goodness_of_fit"], 1)
    # Removing every direction leaves nothing: amplitude -100%, goodness of fit 0.
    gone = overcorrection(np.zeros((6, 6)), gain)
    assert np.allclose(gone["amplitude_change"], -1) and np.allclose(gone["goodness_of_fit"], 0)


def test_covariance_quality_finds_the_cliff_at_the_rank():
    from meg_tokens.meg.deep import covariance_quality

    cov = np.diag([4.0, 2.0, 1.0, 1e-9])
    quality = covariance_quality(cov, rank=3)
    assert np.isclose(quality["condition_within_rank"], 4.0) and quality["cliff_at_rank"] > 1e8


def test_summary_reads_fast_minus_slow_from_the_shared_filters(tmp_path):
    import json

    from meg_tokens.workflows.deep_summary import summarize

    def window(power):
        return {"Left-Cerebellum-Cortex": {"power": power, "null": 1.0},
                "Right-Cerebellum-Cortex": {"power": power, "null": 1.0}}

    def record(subject, condition, pre):
        windows = {f"{w}_{h}": window(pre if w == "enter_pre" else 1.0)
                   for w in ("enter_pre", "enter_post", "go_baseline") for h in ("left", "right")}
        band = {"windows": windows, "pooled_windows": windows, "crosstalk": {}}
        return {"subject": subject, "condition": condition, "run": "1", "stream": "dss", "bands": {"beta": band}}

    for index in range(3):
        for condition, pre in (("Fast", 0.5), ("Slow", 1.0)):
            path = tmp_path / f"deep_H0{index}_{condition}1_dss.json"
            path.write_text(json.dumps(record(f"H0{index}", condition, pre + 0.01 * index)))
    tests = summarize(tmp_path)["tests"]
    fast_slow = tests["dss|beta|enter_pre|modulation|Left-Cerebellum-Cortex"]["fast_minus_slow"]
    assert fast_slow["n"] == 3 and fast_slow["mean"] < -2.5
