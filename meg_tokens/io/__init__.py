"""Shared I/O helpers for MEG Tokens derivatives."""

from .contract import (
    ArrayWithMetadata,
    derivative_path,
    ensure_dir,
    git_provenance,
    load_array,
    load_table,
    save_table,
    save_sidecar,
    require_file,
    save_array,
    sidecar_path,
)
from .layout import DerivativeLayout, StateSpaceLayout

__all__ = [
    "ArrayWithMetadata",
    "derivative_path",
    "DerivativeLayout",
    "StateSpaceLayout",
    "ensure_dir",
    "git_provenance",
    "load_array",
    "load_table",
    "save_table",
    "save_sidecar",
    "require_file",
    "save_array",
    "sidecar_path",
]
