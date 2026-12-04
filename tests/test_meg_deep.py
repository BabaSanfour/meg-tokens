"""Tests for the operator helpers and the leakage summary (no recording needed)."""

import json

import numpy as np
import pytest


def test_real_part_drops_rounding_error_and_refuses_a_real_imaginary_part():
    from meg_tokens.meg.deep import real_part

    values, ratio = real_part(np.array([1.0 + 1e-12j, -2.0]))
    assert np.allclose(values, [1.0, -2.0]) and ratio < 1e-11
    with pytest.raises(ValueError):
        real_part(np.array([1.0 + 0.1j]))


def test_leakage_summary_takes_medians_per_stream_method_and_structure(tmp_path):
    from meg_tokens.workflows.leakage import SHARES, summary

    def shares(own):
        return {"Left-Caudate": {**{part: 0.0 for part in SHARES}, "own": own, "cortex": 1.0 - own}}

    for index, own in enumerate((0.01, 0.02, 0.09)):
        record = {"subject": f"H0{index}", "condition": "Fast", "run": "1", "stream": "dss",
                  "sloreta": shares(own), "lcmv": {"beta": {"pooled": shares(2 * own)}}}
        (tmp_path / f"leakage_H0{index}_Fast1_dss.json").write_text(json.dumps(record))
    result = summary(tmp_path)
    assert result["n_records"] == {"dss": 3}
    assert result["medians"]["dss|sloreta"]["Left-Caudate"]["own"] == 0.02
    assert result["medians"]["dss|lcmv_beta_pooled"]["Left-Caudate"]["own"] == 0.04
    assert result["medians"]["dss|sloreta"]["Left-Caudate"]["cortex"] == 0.98
