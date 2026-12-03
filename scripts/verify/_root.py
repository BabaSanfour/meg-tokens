"""Data root for the doc-verification scripts.

Read from this checkout's ``tokens.toml`` through ``ProjectConfig``, the way
every command and the real-data tests find the data, so these run unchanged on
any machine where the data is configured.
"""

from __future__ import annotations

import os
from pathlib import Path

from meg_tokens.core import ProjectConfig

CONFIG = Path(__file__).resolve().parents[2] / "tokens.toml"


def group_beh() -> Path:
    """The group behavioural derivative directory.

    ``MEG_TOKENS_GROUP_BEH`` overrides it, to check the doc against a copy of a
    run's derivatives (for example the v3 tables synced from the cluster).
    """
    override = os.environ.get("MEG_TOKENS_GROUP_BEH")
    if override:
        return Path(override)
    return ProjectConfig.from_toml(CONFIG).bids_root / "derivatives" / "sub-group" / "beh"
