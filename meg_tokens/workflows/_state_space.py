"""Shared private helpers for state-space analysis workflows."""

from __future__ import annotations

import importlib.metadata
import json
import multiprocessing
import os
import platform
import shutil
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeVar

from meg_tokens.core import StateSpaceConfig
from meg_tokens.io import DerivativeLayout, StateSpaceLayout
from meg_tokens.meg.sources import package_provenance

T = TypeVar("T")
R = TypeVar("R")


def _n_workers(n_tasks: int, *, cap: int) -> int:
    requested = 1
    for name in ("MEG_TOKENS_NUM_WORKERS", "SLURM_CPUS_PER_TASK"):
        raw = os.environ.get(name)
        if raw is None:
            continue
        try:
            value = int(raw)
        except ValueError as exc:
            raise ValueError(f"{name} must be a positive integer, got {raw!r}") from exc
        if value < 1:
            raise ValueError(f"{name} must be a positive integer, got {raw!r}")
        requested = value
        break
    return max(1, min(requested, int(n_tasks), cap))


def _init_worker() -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        return
    threadpool_limits(1)


def _map_tasks(
    worker: Callable[[T], R],
    items: Sequence[T],
    n_workers: int,
    *,
    batch_size: int | None = None,
) -> Iterator[R]:
    """Run ``worker`` over ``items`` serially or in a spawned process pool."""
    if n_workers <= 1:
        for item in items:
            yield worker(item)
        return
    with ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_init_worker,
    ) as pool:
        if batch_size is None:
            yield from pool.map(worker, items)
        else:
            for start in range(0, len(items), batch_size):
                yield from pool.map(worker, items[start : start + batch_size])


def _band_indices(
    file_bands: Sequence[str], wanted: Sequence[str], *, context: str
) -> list[int]:
    lookup = {name: idx for idx, name in enumerate(file_bands)}
    missing = [b for b in wanted if b not in lookup]
    if missing:
        raise ValueError(f"Requested band(s) missing from {context}: {missing}")
    return [lookup[b] for b in wanted]


def _collect_git_info() -> dict[str, dict[str, Any]]:
    import coco_pipe
    import meg_tokens

    mt_parent = Path(meg_tokens.__file__).resolve().parent.parent
    cp_parent = Path(coco_pipe.__file__).resolve().parent.parent
    return {
        "meg_tokens": package_provenance("meg-tokens", mt_parent),
        "coco_pipe": package_provenance("coco-pipe", cp_parent),
    }


def _write_provenance(
    run_layout: StateSpaceLayout,
    *,
    step: str,
    config: StateSpaceConfig,
    config_path: str | Path | None,
    elapsed_s: float,
    health: Mapping[str, Any],
    git_at_start: Mapping[str, Any],
    started_utc: str,
) -> Path:
    run_layout.output_root.mkdir(parents=True, exist_ok=True)
    if config_path is not None:
        src = Path(config_path)
        dst = run_layout.config_copy()
        if src.is_file() and src.resolve() != dst.resolve():
            shutil.copy2(src, dst)

    versions: dict[str, str | None] = {"python": platform.python_version()}
    for name in (
        "numpy", "scipy", "pandas", "scikit-learn", "mne", "h5py", "pyddm", "coco-pipe", "meg-tokens",
    ):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None

    payload = {
        "step": step,
        "started_utc": started_utc,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(float(elapsed_s), 3),
        "host": platform.node(),
        "versions": versions,
        "git": dict(git_at_start),
        "config": config.to_dict(),
        "health": dict(health),
    }
    path = run_layout.provenance(step)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def _discover_subjects(
    config: StateSpaceConfig, meg_layout: DerivativeLayout
) -> list[str]:
    if config.subjects is not None:
        return list(config.subjects)
    pattern = (
        f"derivatives/sub-*/meg/sub-*_task-{config.task}_proc-{config.stream}_"
        f"desc-{config.fit_lock}_trials.tsv"
    )
    found = sorted(
        {
            p.name.split("_", 1)[0].replace("sub-", "")
            for p in meg_layout.root.glob(pattern)
            if p.is_file()
        }
    )
    if not found:
        raise FileNotFoundError(
            f"No trial tables matched {pattern!r} under {meg_layout.root}"
        )
    return found
