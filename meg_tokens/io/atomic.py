"""Atomic file writers shared by deep-source validation workflows."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from meg_tokens.io.contract import _json_default


@contextmanager
def atomic_path(path: str | Path) -> Iterator[Path]:
    """Yield a sibling ``.tmp`` path and atomically replace ``path`` on clean exit."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.stem}.{os.getpid()}.tmp{target.suffix}")
    try:
        yield tmp
        os.replace(tmp, target)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise


def atomic_write_text(path: str | Path, text: str) -> Path:
    """Atomically write UTF-8 text with fsync."""
    target = Path(path)
    with atomic_path(target) as tmp:
        with tmp.open("w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
    return target


def atomic_write_json(path: str | Path, payload: Any) -> Path:
    """Atomically write formatted JSON using the shared contract serializer."""
    return atomic_write_text(path, json.dumps(payload, indent=2, default=_json_default) + "\n")


def format_tsv_value(value: Any) -> str:
    """Format a scalar cell value for tab-separated report tables."""
    if value is None:
        return "n/a"
    if isinstance(value, (bool, np.bool_)):
        return "True" if bool(value) else "False"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        v = float(value)
        return "NaN" if np.isnan(v) else f"{v:.6g}"
    return str(value)


def atomic_write_tsv(path: str | Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    """Atomically write a tab-separated table using the ordered union of all row keys."""
    cols = list(dict.fromkeys(key for row in rows for key in row))
    lines = ["\t".join(cols)]
    for row in rows:
        lines.append("\t".join(format_tsv_value(row.get(col)) for col in cols))
    return atomic_write_text(path, "\n".join(lines) + "\n")


def write_hdf5_tree(
    path: str | Path,
    tree: Mapping[str, Any],
    *,
    attrs: Mapping[str, Any] | None = None,
    compress_min_size: int | None = None,
    compression_opts: int = 4,
) -> Path:
    """Atomically write nested dict/array trees and root attributes to an HDF5 file."""
    def _populate(group: h5py.Group, mapping: Mapping[str, Any]) -> None:
        for key, value in mapping.items():
            if isinstance(value, Mapping):
                _populate(group.require_group(key), value)
                continue
            arr = (
                np.asarray(value, dtype="S")
                if isinstance(value, (list, tuple)) and value and isinstance(value[0], str)
                else np.asarray(value)
            )
            if compress_min_size is not None and arr.ndim >= 2 and arr.size > compress_min_size:
                group.create_dataset(key, data=arr, compression="gzip", compression_opts=compression_opts)
            else:
                group.create_dataset(key, data=arr)

    target = Path(path)
    with atomic_path(target) as tmp:
        with h5py.File(tmp, "w") as handle:
            if attrs:
                for key, val in attrs.items():
                    handle.attrs[key] = np.asarray(val, dtype=np.float64) if isinstance(val, list) else val
            _populate(handle, tree)
            handle.flush()
        fd = os.open(tmp, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    return target


def atomic_save_figure(fig: Any, path: str | Path, **kwargs: Any) -> Path:
    """Atomically save a Matplotlib figure via ``fig.savefig``."""
    target = Path(path)
    with atomic_path(target) as tmp:
        fig.savefig(tmp, **kwargs)
    return target
