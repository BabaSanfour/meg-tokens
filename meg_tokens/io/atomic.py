"""Atomic file writers shared by deep-source validation workflows."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterator, Mapping, Sequence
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


def atomic_write_tsv(
    path: str | Path,
    rows: Sequence[Mapping[str, Any]],
    columns: Sequence[str] | None = None,
) -> Path:
    """Atomically write a tab-separated table preserving exact column order."""
    cols = list(columns) if columns is not None else (list(rows[0]) if rows else [])
    lines = ["\t".join(cols)]
    for row in rows:
        lines.append("\t".join(format_tsv_value(row.get(col)) for col in cols))
    return atomic_write_text(path, "\n".join(lines) + "\n")


def atomic_write_hdf5(path: str | Path, writer: Callable[[h5py.File], None]) -> Path:
    """Atomically write an HDF5 file via a caller-supplied populate callback."""
    target = Path(path)
    with atomic_path(target) as tmp:
        with h5py.File(tmp, "w") as handle:
            writer(handle)
            handle.flush()
    return target


def atomic_save_figure(fig: Any, path: str | Path, **kwargs: Any) -> Path:
    """Atomically save a Matplotlib figure via ``fig.savefig``."""
    target = Path(path)
    with atomic_path(target) as tmp:
        fig.savefig(tmp, **kwargs)
    return target
