import pytest

from meg_tokens.core import (
    ProjectConfig,
    condition_key,
    constants as C,
    normalize_condition,
    parse_run_label,
)


def test_project_config_rejects_unknown_fields(tmp_path):
    config = tmp_path / "tokens.toml"
    config.write_text('[project]\ndata_root = "/data"\nunexpected = "value"\n')
    with pytest.raises(ValueError, match="Unknown project configuration fields"):
        ProjectConfig.from_toml(config)


def test_condition_labels_mad_constant_and_run_label_parsing():
    assert C.TASK_CONDITIONS == ("Fast", "Slow")
    assert C.ALL_CONDITIONS == ("Fast", "Slow", "RT")
    assert C.TASK_CONDITION_KEYS == ("fast", "slow")
    assert C.BEHAVIOR_ANALYSIS_CONDITIONS == ("all", "fast", "slow")
    assert C.CONDITION_KEYS == {"Fast": "fast", "Slow": "slow", "RT": "rt"}
    assert C.CONDITION_BY_KEY == {"fast": "Fast", "slow": "Slow", "rt": "RT"}
    assert C.MAD_TO_SD == 1.4826
    assert parse_run_label("RT1") == ("1", "RT")
    assert parse_run_label("Slow2") == ("2", "Slow")
    assert parse_run_label("fast3") == ("3", "Fast")
    assert [normalize_condition(v) for v in ("fast", "Slow", "rt")] == ["Fast", "Slow", "RT"]
    assert [condition_key(v) for v in C.ALL_CONDITIONS] == ["fast", "slow", "rt"]
