"""Unified git and runtime provenance helpers built on ``coco_pipe.utils``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import subprocess
from typing import Any
from urllib.parse import urlparse
from urllib.request import url2pathname

from coco_pipe.utils import get_environment_info, get_package_version

REPO_ROOT = Path(__file__).resolve().parents[2]

STATE_SPACE_PACKAGES: tuple[str, ...] = (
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


def _run_git(cwd: Path, *args: str) -> tuple[str | None, str | None]:
    """Run ``git`` in ``cwd``; return ``(stdout, None)`` or ``(None, error_detail)``."""
    try:
        out = subprocess.check_output(
            ["git", "-C", str(cwd), *args], stderr=subprocess.PIPE, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        detail = (
            exc.stderr.strip()
            if isinstance(exc, subprocess.CalledProcessError) and exc.stderr
            else str(exc)
        )
        return None, detail or f"git {' '.join(args)} failed"
    return out, None


def git_provenance(*, repo_dir: Path | None = None) -> dict[str, Any]:
    """Return the package repository 40-char HEAD commit and dirty flag."""
    target = REPO_ROOT if repo_dir is None else Path(repo_dir)
    commit, _ = _run_git(target, "rev-parse", "HEAD")
    status, _ = _run_git(target, "status", "--porcelain")
    return {"git_commit": commit or "", "git_dirty": bool(status)}


def provenance_metadata(
    *, hdf5: bool = False, repo_dir: Path | None = None
) -> dict[str, str | bool | None]:
    """Commit, dirty flag, and MNE version stored on source-space outputs.

    Pass ``hdf5=True`` when updating HDF5 attributes, where ``None`` cannot be
    stored: an unavailable commit is written as ``""`` and ``git_dirty`` is
    omitted when git is unavailable.
    """
    target = REPO_ROOT if repo_dir is None else Path(repo_dir)
    commit, _ = _run_git(target, "rev-parse", "HEAD")
    commit = commit or None
    dirty, _ = (
        (None, None)
        if commit is None
        else _run_git(target, "status", "--porcelain", "--untracked-files=no")
    )
    record: dict[str, str | bool | None] = {
        "git_commit": "" if hdf5 and commit is None else commit,
        "mne_version": get_package_version("mne"),
    }
    if dirty is not None:
        record["git_dirty"] = bool(dirty)
    return record


def package_provenance(dist_name: str, repo_dir: Path) -> dict[str, Any]:
    """Commit, branch, and dirty state for an editable checkout or installed package.

    Checks ``git rev-parse --show-toplevel == repo_dir`` first so a nested
    ``.venv/.../site-packages`` cannot inherit an enclosing checkout's commit,
    then falls back to the distribution's PEP 610 ``direct_url.json``.
    """
    resolved = repo_dir.resolve()

    def _fail(reason: str, path: Path) -> dict[str, Any]:
        return {
            "commit": None,
            "branch": None,
            "dirty": None,
            "source": None,
            "reason": reason,
            "path": str(path),
        }

    def _git_checkout(target: Path) -> dict[str, Any]:
        top, err = _run_git(target, "rev-parse", "--show-toplevel")
        if top is None:
            return _fail(err or "git rev-parse failed", target)
        toplevel = Path(top).resolve()
        if toplevel != target:
            return _fail(
                f"{target} is not a git checkout root (enclosing repo: {toplevel})",
                target,
            )
        commit, err = _run_git(target, "rev-parse", "HEAD")
        if commit is None:
            return _fail(err or "git rev-parse failed", target)
        branch, err = _run_git(target, "rev-parse", "--abbrev-ref", "HEAD")
        if branch is None:
            return _fail(err or "git rev-parse failed", target)
        status, err = _run_git(target, "status", "--porcelain")
        if status is None:
            return _fail(err or "git status failed", target)
        return {
            "commit": commit,
            "branch": branch,
            "dirty": bool(status),
            "source": "git",
            "reason": None,
            "path": str(target),
        }

    git_info = _git_checkout(resolved)
    if git_info["commit"] is not None:
        return git_info

    try:
        raw = importlib.metadata.distribution(dist_name).read_text("direct_url.json")
    except importlib.metadata.PackageNotFoundError:
        raw, direct_reason = None, f"distribution {dist_name!r} is not installed"
    else:
        direct_reason = (
            f"distribution {dist_name!r} has no direct_url.json" if not raw else ""
        )

    if raw:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            direct_reason = f"invalid direct_url.json for {dist_name!r}: {exc}"
        else:
            vcs_info = data.get("vcs_info")
            commit = (
                vcs_info.get("commit_id") if isinstance(vcs_info, Mapping) else None
            )
            if commit:
                return {
                    "commit": str(commit),
                    "branch": None,
                    "dirty": False,
                    "source": "direct_url.json",
                    "reason": None,
                    "path": str(resolved),
                }
            url = data.get("url")
            if isinstance(url, str) and url.startswith("file://"):
                src_dir = Path(url2pathname(urlparse(url).path)).resolve()
                file_info = _git_checkout(src_dir)
                if file_info["commit"] is not None:
                    return file_info
                direct_reason = str(file_info["reason"])
            else:
                direct_reason = (
                    f"direct_url.json for {dist_name!r} has no vcs_info.commit_id"
                )

    git_info["reason"] = f"{git_info['reason']}; {direct_reason}"
    return git_info


def runtime_versions(
    packages: Sequence[str], *, missing: str | None = None
) -> dict[str, str | None]:
    """Return installed package versions via ``coco_pipe.utils.get_environment_info``."""
    env = get_environment_info(cwd=REPO_ROOT, packages={p: p for p in packages})
    return {
        name: missing if ver == "Unknown" else ver
        for name, ver in env["versions"].items()
    }


def collect_step_git() -> dict[str, dict[str, Any]]:
    """Collect git/install provenance for ``meg-tokens`` and ``coco-pipe``."""
    import coco_pipe
    import meg_tokens

    mt_parent = Path(meg_tokens.__file__).resolve().parent.parent
    cp_parent = Path(coco_pipe.__file__).resolve().parent.parent
    return {
        "meg_tokens": package_provenance("meg-tokens", mt_parent),
        "coco_pipe": package_provenance("coco-pipe", cp_parent),
    }


def write_step_provenance(
    run_layout: Any,
    *,
    step: str,
    config: Any,
    config_path: str | Path | None,
    elapsed_s: float,
    health: Mapping[str, Any],
    git_at_start: Mapping[str, Any],
    started_utc: str,
) -> Path:
    """Copy the run TOML and write ``<step>_provenance.json``."""
    run_layout.output_root.mkdir(parents=True, exist_ok=True)
    if config_path is not None:
        src = Path(config_path)
        dst = run_layout.config_copy()
        if src.is_file() and src.resolve() != dst.resolve():
            shutil.copy2(src, dst)

    env = get_environment_info(
        cwd=REPO_ROOT, packages={p: p for p in STATE_SPACE_PACKAGES}
    )
    versions: dict[str, str | None] = {"python": env["python_version"]}
    for name in STATE_SPACE_PACKAGES:
        ver = env["versions"].get(name, "Unknown")
        versions[name] = None if ver == "Unknown" else ver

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
