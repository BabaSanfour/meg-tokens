"""Derivative path, tabular, and JSON sidecar I/O contract.

The project uses MNE-native files for raw/epochs/source objects, HDF5 for
analysis tensors, and TSV/CSV tables with JSON sidecars.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Mapping, Optional, Union

import numpy as np
import pandas as pd


PathLike = Union[str, Path]


def ensure_dir(path: PathLike) -> Path:
    """Create a directory if needed and return it as a ``Path``."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def require_file(path: PathLike, *, purpose: Optional[str] = None) -> Path:
    """Return an existing file path or raise a clear input error."""
    file_path = Path(path)
    if not file_path.is_file():
        detail = f" for {purpose}" if purpose else ""
        raise FileNotFoundError(f"Required input file{detail} does not exist: {file_path}")
    return file_path


def _clean_entity(value: Optional[Union[str, int]]) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    for prefix in ("sub-", "task-", "run-", "space-", "desc-", "proc-"):
        if text.startswith(prefix):
            text = text[len(prefix) :]
            break
    return "".join(ch for ch in text.replace(" ", "") if ch.isalnum() or ch in ("-", "+"))


def _clean_extension(extension: str) -> str:
    if extension == "":
        return ""
    return extension if extension.startswith(".") else f".{extension}"


def derivative_path(
    root: PathLike,
    *,
    subject: str,
    suffix: str,
    extension: str,
    datatype: str = "meg",
    task: str = "tokens",
    run: Optional[Union[str, int]] = None,
    processing: Optional[str] = None,
    space: Optional[str] = None,
    description: Optional[str] = None,
) -> Path:
    """Build a BIDS-derivatives-style output path.

    Non-standard analysis dimensions such as condition, alignment, band, ROI,
    and parcellation belong in the JSON sidecar metadata. Use ``description``
    only as a compact filename discriminator when multiple outputs share the
    same BIDS entities and suffix.
    """
    # mne_bids.BIDSPath(check=False) rejects hyphens inside `description`, which existing cohort derivatives use.
    subject_clean = _clean_entity(subject)
    if subject_clean is None:
        raise ValueError("subject is required")

    entities: list[tuple[str, Optional[str]]] = [
        ("sub", subject_clean),
        ("task", _clean_entity(task)),
        ("run", _clean_entity(run)),
        ("proc", _clean_entity(processing)),
        ("space", _clean_entity(space)),
        ("desc", _clean_entity(description)),
    ]
    stem = "_".join(f"{key}-{value}" for key, value in entities if value is not None)
    filename = f"{stem}_{_clean_entity(suffix) or suffix}{_clean_extension(extension)}"
    return Path(root) / "derivatives" / f"sub-{subject_clean}" / datatype / filename


def sidecar_path(array_path: PathLike) -> Path:
    """Return the JSON sidecar path for a derivative file."""
    path = Path(array_path)
    if path.suffix:
        return path.with_suffix(".json")
    return path.with_name(f"{path.name}.json")


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def save_table(
    path: PathLike,
    table: pd.DataFrame,
    *,
    metadata: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Save a tabular derivative with a JSON sidecar."""
    out_path = Path(path)
    ensure_dir(out_path.parent)
    sep = "\t" if out_path.suffix == ".tsv" else ","
    table.to_csv(out_path, index=False, sep=sep)
    save_sidecar(
        out_path,
        {
            "format": "tsv+json" if sep == "\t" else "csv+json",
            "schema_version": 1,
            "n_rows": int(len(table)),
            "columns": list(table.columns),
            "metadata": metadata or {},
        },
    )
    return out_path


def load_table(
    path: PathLike,
    *,
    converters: Optional[Mapping[str, Any]] = None,
) -> pd.DataFrame:
    """Load a tabular derivative without applying domain-specific semantics."""
    table_path = require_file(path, purpose="tabular derivative")
    sep = "\t" if table_path.suffix == ".tsv" else ","
    return pd.read_csv(table_path, sep=sep, converters=converters)


def git_provenance() -> dict[str, Any]:
    """Return the package repository HEAD commit and dirty flag."""
    repo_root = Path(__file__).resolve().parents[2]
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
    )
    return {"git_commit": commit, "git_dirty": dirty}


def save_sidecar(path: PathLike, metadata: Mapping[str, Any]) -> Path:
    """Write a JSON sidecar next to any derivative file or file base."""
    out_path = sidecar_path(path)
    ensure_dir(out_path.parent)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, sort_keys=True, default=_json_default)
        f.write("\n")
    return out_path
