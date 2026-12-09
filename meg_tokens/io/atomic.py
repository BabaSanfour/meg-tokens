"""Atomic file writers shared by deep-source validation workflows."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
from coco_pipe.io import atomic_path
from coco_pipe.io import write_json as _coco_write_json


def _to_jsonable(value: Any) -> Any:
    """Convert NumPy scalars/arrays, paths, and mappings to plain JSON primitives."""
    if isinstance(value, Mapping):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def atomic_write_json(path: str | Path, payload: Any) -> Path:
    """Atomically write formatted JSON via ``coco_pipe.io.write_json``."""
    return _coco_write_json(Path(path), _to_jsonable(payload), atomic=True, indent=2)


def format_tsv_value(value: Any) -> str:
    """Format a scalar cell value for tab-separated report tables."""
    if value is None:
        return "n/a"
    if isinstance(value, (bool, np.bool_)):
        return "True" if bool(value) else "False"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        val = float(value)
        return "NaN" if np.isnan(val) else f"{val:.6g}"
    return str(value)


def atomic_write_tsv(path: str | Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    """Atomically write a tab-separated table using ``pandas.DataFrame.to_csv``."""
    # contract.save_table writes an extra JSON sidecar, picks sep from suffix (.tmp -> comma),
    # and emits empty strings for NaN/None; pandas inside atomic_path keeps exact TSV cells.
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    cols = list(dict.fromkeys(key for row in rows for key in row))
    formatted = [{col: format_tsv_value(row.get(col)) for col in cols} for row in rows]
    frame = pd.DataFrame(formatted, columns=cols)
    with atomic_path(target) as tmp:
        frame.to_csv(tmp, sep="\t", index=False, lineterminator="\n")
    return target


def write_hdf5_tree(
    path: str | Path,
    tree: Mapping[str, Any],
    *,
    attrs: Mapping[str, Any] | None = None,
    compress_min_size: int | None = None,
    compression_opts: int = 4,
) -> Path:
    """Atomically write nested dict/array trees via ``xarray.DataTree.to_netcdf``."""
    nodes: dict[str, xr.Dataset] = {}
    encoding: dict[str, dict[str, dict[str, Any]]] = {}

    def _collect(
        prefix: str,
        mapping: Mapping[str, Any],
        node_attrs: Mapping[str, Any] | None,
    ) -> None:
        data_vars: dict[str, tuple[tuple[str, ...], np.ndarray]] = {}
        enc: dict[str, dict[str, Any]] = {}
        for key, value in mapping.items():
            if isinstance(value, Mapping):
                child_path = f"{prefix}/{key}" if prefix else f"/{key}"
                _collect(child_path, value, None)
                continue
            is_str_seq = (
                isinstance(value, (list, tuple))
                and bool(value)
                and isinstance(value[0], str)
            )
            if is_str_seq:
                arr = np.asarray(value, dtype=object)
                enc[key] = {"dtype": str}
            else:
                arr = np.asarray(value)
                if arr.dtype.kind == "U":
                    enc[key] = {"dtype": str}
                elif arr.dtype == np.bool_:
                    arr = arr.astype(np.uint8)
            dims = tuple(f"{key}_d{i}" for i in range(arr.ndim))
            data_vars[key] = (dims, arr)
            if (
                compress_min_size is not None
                and arr.ndim >= 2
                and arr.size > compress_min_size
            ):
                var_enc = enc.setdefault(key, {})
                var_enc["zlib"] = True
                var_enc["complevel"] = int(compression_opts)

        clean_attrs: dict[str, Any] = {}
        for attr_key, attr_val in (node_attrs or {}).items():
            if isinstance(attr_val, (bool, np.bool_)):
                clean_attrs[attr_key] = int(attr_val)
            elif isinstance(attr_val, list):
                clean_attrs[attr_key] = np.asarray(attr_val, dtype=np.float64)
            else:
                clean_attrs[attr_key] = attr_val
        group_path = prefix or "/"
        nodes[group_path] = xr.Dataset(data_vars, attrs=clean_attrs)
        if enc:
            encoding[group_path] = enc

    _collect("", tree, attrs)
    datatree = xr.DataTree.from_dict(nodes)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(target) as tmp:
        datatree.to_netcdf(tmp, engine="h5netcdf", encoding=encoding or None)
    return target


def atomic_save_figure(fig: Any, path: str | Path, **kwargs: Any) -> Path:
    """Atomically save a Matplotlib figure via ``fig.savefig``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    save_kwargs = dict(kwargs)
    if "format" not in save_kwargs and target.suffix:
        save_kwargs["format"] = target.suffix.lstrip(".")
    with atomic_path(target) as tmp:
        fig.savefig(tmp, **save_kwargs)
    return target
