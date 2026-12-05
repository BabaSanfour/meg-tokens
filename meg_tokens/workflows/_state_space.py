"""Shared private helpers for state-space analysis workflows."""

from __future__ import annotations

import importlib.metadata
import json
import multiprocessing
import os
import platform
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlparse
from urllib.request import url2pathname

import numpy as np

from meg_tokens.core import StateSpaceConfig
from meg_tokens.io import DerivativeLayout, StateSpaceLayout


def _mp_context() -> multiprocessing.context.BaseContext:
    return multiprocessing.get_context("spawn")


def _parse_positive_int_env(name: str) -> int | None:
    raw = os.environ.get(name)
    if raw is None:
        return None
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive integer, got {raw!r}") from exc
    if value < 1:
        raise ValueError(f"{name} must be a positive integer, got {raw!r}")
    return value


def _n_workers(n_tasks: int, *, cap: int = 8) -> int:
    requested = _parse_positive_int_env("MEG_TOKENS_NUM_WORKERS")
    if requested is None:
        requested = _parse_positive_int_env("SLURM_CPUS_PER_TASK")
    if requested is None:
        requested = 1
    return max(1, min(requested, int(n_tasks), cap))


def _init_worker() -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        return
    threadpool_limits(1)


def _git_info(repo_dir: Path) -> dict[str, Any]:
    """Read git commit, branch, and clean-tree state via ``git rev-parse``.

    Only succeeds when ``repo_dir`` is itself the top-level directory of a git
    checkout, preventing a ``site-packages`` directory inside a nested ``.venv``
    from inheriting an enclosing repository's commit. Unknown values are
    recorded as ``None`` with an explicit ``reason``, never placeholders or
    fallback files.
    """
    resolved = repo_dir.resolve()
    try:
        toplevel = Path(
            subprocess.check_output(
                ["git", "-C", str(resolved), "rev-parse", "--show-toplevel"],
                stderr=subprocess.PIPE,
                text=True,
            ).strip()
        ).resolve()
        if toplevel != resolved:
            return {
                "commit": None,
                "branch": None,
                "dirty": None,
                "source": None,
                "reason": (
                    f"{resolved} is not a git checkout root "
                    f"(enclosing repo: {toplevel})"
                ),
                "path": str(resolved),
            }
        commit = subprocess.check_output(
            ["git", "-C", str(resolved), "rev-parse", "HEAD"],
            stderr=subprocess.PIPE,
            text=True,
        ).strip()
        branch = subprocess.check_output(
            ["git", "-C", str(resolved), "rev-parse", "--abbrev-ref", "HEAD"],
            stderr=subprocess.PIPE,
            text=True,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "-C", str(resolved), "status", "--porcelain"],
                stderr=subprocess.PIPE,
                text=True,
            ).strip()
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        detail = exc.stderr.strip() if isinstance(exc, subprocess.CalledProcessError) and exc.stderr else str(exc)
        return {
            "commit": None,
            "branch": None,
            "dirty": None,
            "source": None,
            "reason": detail or "git rev-parse failed",
            "path": str(resolved),
        }
    return {
        "commit": commit,
        "branch": branch,
        "dirty": dirty,
        "source": "git",
        "reason": None,
        "path": str(resolved),
    }


def _distribution_vcs_commit(dist_name: str, *, pkg_parent: Path) -> dict[str, Any]:
    """Read provenance from an installed distribution's PEP 610 ``direct_url.json``."""
    try:
        dist = importlib.metadata.distribution(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return {
            "commit": None,
            "branch": None,
            "dirty": None,
            "source": None,
            "reason": f"distribution {dist_name!r} is not installed",
            "path": str(pkg_parent),
        }
    raw = dist.read_text("direct_url.json")
    if not raw:
        return {
            "commit": None,
            "branch": None,
            "dirty": None,
            "source": None,
            "reason": f"distribution {dist_name!r} has no direct_url.json",
            "path": str(pkg_parent),
        }
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        return {
            "commit": None,
            "branch": None,
            "dirty": None,
            "source": None,
            "reason": f"invalid direct_url.json for {dist_name!r}: {exc}",
            "path": str(pkg_parent),
        }
    vcs_info = data.get("vcs_info")
    commit = vcs_info.get("commit_id") if isinstance(vcs_info, Mapping) else None
    if commit:
        return {
            "commit": str(commit),
            "branch": None,
            "dirty": False,
            "source": "direct_url.json",
            "reason": None,
            "path": str(pkg_parent),
        }
    url = data.get("url")
    if isinstance(url, str) and url.startswith("file://"):
        parsed = urlparse(url)
        src_dir = Path(url2pathname(parsed.path)).resolve()
        return _git_info(src_dir)
    return {
        "commit": None,
        "branch": None,
        "dirty": None,
        "source": None,
        "reason": f"direct_url.json for {dist_name!r} has no vcs_info.commit_id",
        "path": str(pkg_parent),
    }


def _package_provenance(dist_name: str, *, pkg_parent: Path) -> dict[str, Any]:
    """Read provenance for an editable checkout or a non-editable installed package."""
    git_info = _git_info(pkg_parent)
    if git_info["commit"] is not None:
        return git_info
    direct_info = _distribution_vcs_commit(dist_name, pkg_parent=pkg_parent)
    if direct_info["commit"] is not None:
        return direct_info
    git_info["reason"] = f"{git_info['reason']}; {direct_info['reason']}"
    return git_info


def _collect_git_info() -> dict[str, dict[str, Any]]:
    import coco_pipe
    import meg_tokens

    mt_parent = Path(meg_tokens.__file__).resolve().parent.parent
    cp_parent = Path(coco_pipe.__file__).resolve().parent.parent
    return {
        "meg_tokens": _package_provenance("meg-tokens", pkg_parent=mt_parent),
        "coco_pipe": _package_provenance("coco-pipe", pkg_parent=cp_parent),
    }


def _package_versions() -> dict[str, str | None]:
    names = (
        "numpy",
        "scipy",
        "pandas",
        "scikit-learn",
        "mne",
        "h5py",
        "pyddm",
        "coco-pipe",
        "meg-tokens",
    )
    versions: dict[str, str | None] = {"python": platform.python_version()}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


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

    payload = {
        "step": step,
        "started_utc": started_utc,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(float(elapsed_s), 3),
        "host": platform.node(),
        "versions": _package_versions(),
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


def _decode_str(values: np.ndarray) -> list[str]:
    return [v.decode("utf-8") if isinstance(v, (bytes, np.bytes_)) else str(v) for v in values]
