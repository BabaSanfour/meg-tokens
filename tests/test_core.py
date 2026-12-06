import pytest

from meg_tokens.core import ProjectConfig


def test_project_config_rejects_unknown_fields(tmp_path):
    config = tmp_path / "tokens.toml"
    config.write_text('[project]\ndata_root = "/data"\nunexpected = "value"\n')
    with pytest.raises(ValueError, match="Unknown project configuration fields"):
        ProjectConfig.from_toml(config)
