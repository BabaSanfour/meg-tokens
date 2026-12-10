"""Unified git and runtime provenance helpers built on ``coco_pipe.utils``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import shutil
from typing import Any

from coco_pipe.utils import get_environment_info

REPO_ROOT = Path(__file__).resolve().parents[2]
STATE_SPACE_PACKAGES: tuple[str, ...] = (
    "numpy",
    "scipy",
    "pandas",
    "scikit-learn",
    "mne",
    "mne-bids",
    "h5py",
    "pyddm",
    "coco-pipe",
    "meg-tokens",
)
DEEP_SOURCES_PACKAGES: tuple[str, ...] = ("mne", "coco-pipe")


def runtime_provenance(
    *,
    packages: Sequence[str] | None = None,
    repo_dir: Path | None = None,
    hdf5: bool = False,
) -> dict[str, Any]:
    """Return git state and optional package versions via ``get_environment_info``."""
    target = REPO_ROOT if repo_dir is None else Path(repo_dir)
    pkg_map = {name: name for name in packages} if packages else None
    env = get_environment_info(cwd=target, packages=pkg_map, short_hash=False)
    git_hash = env.get("git_hash")
    commit = None if git_hash in (None, "", "Unknown") else str(git_hash)
    dirty = env.get("git_dirty")

    record: dict[str, Any] = {
        "git_commit": "" if hdf5 and commit is None else commit,
    }
    if dirty is not None:
        record["git_dirty"] = bool(dirty)
    if packages:
        missing = "" if hdf5 else None
        versions = {
            name: (
                missing
                if (ver := env["versions"].get(name, "Unknown")) in (None, "Unknown")
                else ver
            )
            for name in packages
        }
        if hdf5:
            for name, ver in versions.items():
                record[f"{name.replace('-', '_')}_version"] = ver
        else:
            record["versions"] = {"python": env["python_version"], **versions}
    return record


def write_step_provenance(
    run_layout: Any,
    *,
    step: str,
    config: Any,
    config_path: str | Path | None,
    elapsed_s: float,
    health: Mapping[str, Any],
    started_utc: str,
    env_at_start: Mapping[str, Any],
) -> Path:
    """Copy the run TOML and write ``<step>_provenance.json``."""
    run_layout.output_root.mkdir(parents=True, exist_ok=True)
    if config_path is not None:
        src = Path(config_path)
        dst = run_layout.config_copy()
        if src.is_file() and src.resolve() != dst.resolve():
            shutil.copy2(src, dst)

    git = {key: env_at_start[key] for key in ("git_commit", "git_dirty") if key in env_at_start}
    payload = {
        "step": step,
        "started_utc": started_utc,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(float(elapsed_s), 3),
        "host": platform.node(),
        "versions": dict(env_at_start.get("versions", {})),
        "git": git,
        "config": config.to_dict(),
        "health": dict(health),
    }
    path = run_layout.provenance(step)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path
