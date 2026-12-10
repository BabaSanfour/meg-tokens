"""Derivative path, tabular, JSON, and HDF5 I/O contract.

The project uses MNE-native files for raw/epochs/source objects, HDF5 for
analysis tensors, and TSV/CSV tables with JSON sidecars.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Optional, Union

import h5py
import numpy as np
import pandas as pd
from coco_pipe.io import atomic_path

from meg_tokens.core.constants import DEFAULT_TASK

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
    task: str = DEFAULT_TASK,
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
    # BIDSPath rejects hyphens inside `description` (checked in mne-bids 0.21.0).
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
    """Convert NumPy values, paths, and mappings to JSON-serializable objects."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def save_json(
    path: PathLike,
    payload: Any,
    *,
    sort_keys: bool = False,
) -> Path:
    """Atomically write formatted JSON with a trailing newline."""
    out_path = Path(path)
    ensure_dir(out_path.parent)
    text = json.dumps(payload, indent=2, sort_keys=sort_keys, default=_json_default) + "\n"
    with atomic_path(out_path) as tmp:
        Path(tmp).write_text(text, encoding="utf-8")
    return out_path


def save_sidecar(path: PathLike, metadata: Mapping[str, Any]) -> Path:
    """Write a JSON sidecar next to any derivative file or file base."""
    return save_json(sidecar_path(path), metadata, sort_keys=True)


def _format_cell(value: Any) -> str:
    """Format a scalar cell value for compact report tables."""
    if value is None or value is pd.NA:
        return "n/a"
    if isinstance(value, (bool, np.bool_)):
        return "True" if bool(value) else "False"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        val = float(value)
        return "NaN" if np.isnan(val) else f"{val:.6g}"
    return str(value)


def save_table(
    path: PathLike,
    table: pd.DataFrame | Sequence[Mapping[str, Any]],
    *,
    metadata: Optional[Mapping[str, Any]] = None,
    sidecar: bool = True,
    format_cells: bool = False,
) -> Path:
    """Atomically save a tabular derivative with an optional JSON sidecar."""
    out_path = Path(path)
    ensure_dir(out_path.parent)
    sep = "\t" if out_path.suffix == ".tsv" else ","
    if isinstance(table, pd.DataFrame):
        frame = table.map(_format_cell) if format_cells else table
    else:
        cols = list(dict.fromkeys(key for row in table for key in row))
        if format_cells:
            rows = [{col: _format_cell(row.get(col)) for col in cols} for row in table]
            frame = pd.DataFrame(rows, columns=cols)
        else:
            frame = pd.DataFrame(table, columns=cols)
    with atomic_path(out_path) as tmp:
        frame.to_csv(tmp, index=False, sep=sep, lineterminator="\n")
    if sidecar:
        save_sidecar(
            out_path,
            {
                "format": "tsv+json" if sep == "\t" else "csv+json",
                "schema_version": 1,
                "n_rows": int(len(frame)),
                "columns": list(frame.columns),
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
    return pd.read_csv(table_path, sep=sep, converters=converters, low_memory=False)


def _is_str_sequence(value: Any) -> bool:
    return isinstance(value, (list, tuple)) and bool(value) and isinstance(value[0], str)


def _write_h5_group(
    group: h5py.Group,
    mapping: Mapping[str, Any],
    *,
    compress_min_size: int | None,
    compression_opts: int,
) -> None:
    str_dtype = h5py.string_dtype(encoding="utf-8")
    for key, value in mapping.items():
        if isinstance(value, Mapping):
            _write_h5_group(
                group.create_group(key),
                value,
                compress_min_size=compress_min_size,
                compression_opts=compression_opts,
            )
            continue
        if isinstance(value, str):
            group.create_dataset(key, data=value, dtype=str_dtype)
            continue
        create_kwargs: dict[str, Any] = {}
        if _is_str_sequence(value):
            data: Any = np.asarray(value, dtype=object)
            create_kwargs["dtype"] = str_dtype
        elif isinstance(value, np.ndarray):
            is_obj_str = (
                value.dtype == object
                and value.size > 0
                and isinstance(value.flat[0], str)
            )
            if value.dtype.kind == "U" or is_obj_str:
                data = np.asarray(value, dtype=object)
                create_kwargs["dtype"] = str_dtype
            else:
                data = value
        else:
            data = np.asarray(value)
            if data.dtype.kind == "U":
                data = np.asarray(value, dtype=object)
                create_kwargs["dtype"] = str_dtype
        if (
            compress_min_size is not None
            and isinstance(data, np.ndarray)
            and data.ndim >= 2
            and data.size > compress_min_size
        ):
            create_kwargs["compression"] = "gzip"
            create_kwargs["compression_opts"] = int(compression_opts)
        group.create_dataset(key, data=data, **create_kwargs)


def write_hdf5_tree(
    path: PathLike,
    tree: Mapping[str, Any],
    *,
    attrs: Optional[Mapping[str, Any]] = None,
    compress_min_size: Optional[int] = None,
    compression_opts: int = 4,
) -> Path:
    """Atomically write nested dicts, arrays, strings, and scalars to an HDF5 file."""
    out_path = Path(path)
    ensure_dir(out_path.parent)
    with atomic_path(out_path) as tmp:
        with h5py.File(tmp, "w") as handle:
            _write_h5_group(
                handle,
                tree,
                compress_min_size=compress_min_size,
                compression_opts=compression_opts,
            )
            if attrs:
                handle.attrs.update(attrs)
    return out_path
