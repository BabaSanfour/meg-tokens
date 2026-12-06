import pytest

from meg_tokens.core import ProjectConfig


def test_project_config_rejects_unknown_fields():
    with pytest.raises(ValueError, match="Unknown project configuration fields"):
        ProjectConfig.from_mapping({"data_root": "/data", "unexpected": "value"})
