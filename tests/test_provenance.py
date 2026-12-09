"""Provenance metadata via ``runtime_provenance`` and staged subject resolution."""

from __future__ import annotations

import json
import platform
import subprocess

import h5py
import mne
import numpy as np
import pytest

from meg_tokens.core import StateSpaceConfig
from meg_tokens.io import DerivativeLayout, StateSpaceLayout
from meg_tokens.io import provenance as provenance_io
from meg_tokens.io.provenance import (
    STATE_SPACE_PACKAGES,
    runtime_provenance,
    write_step_provenance,
)
from meg_tokens.meg.meg_bids import resolve_subjects


def _init_git_repo(repo) -> tuple[str, object]:
    repo.mkdir()

    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args],
            cwd=repo,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    git("init")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.com")
    tracked = repo / "tracked.txt"
    tracked.write_text("initial\n", encoding="utf-8")
    git("add", "tracked.txt")
    git("commit", "-m", "init")
    sha = git("rev-parse", "HEAD").stdout.strip()
    assert len(sha) == 40
    return sha, tracked


def test_runtime_provenance_git_states_and_packages(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    sha, tracked = _init_git_repo(repo)

    monkeypatch.setattr(provenance_io, "REPO_ROOT", repo)
    assert runtime_provenance() == {"git_commit": sha, "git_dirty": False}

    with_pkgs = runtime_provenance(packages=("mne", "not-installed-dist-xyz"))
    assert with_pkgs == {
        "git_commit": sha,
        "git_dirty": False,
        "versions": {
            "python": platform.python_version(),
            "mne": mne.__version__,
            "not-installed-dist-xyz": None,
        },
    }

    tracked.write_text("modified\n", encoding="utf-8")
    assert runtime_provenance()["git_dirty"] is True

    h5_meta = runtime_provenance(packages=("mne", "not-installed-dist-xyz"), hdf5=True)
    assert h5_meta == {
        "git_commit": sha,
        "git_dirty": True,
        "mne_version": mne.__version__,
        "not_installed_dist_xyz_version": "",
    }
    h5_probe = tmp_path / "probe.h5"
    with h5py.File(h5_probe, "w") as handle:
        handle.attrs.update(h5_meta)
    with h5py.File(h5_probe, "r") as handle:
        assert isinstance(handle.attrs["git_dirty"], (bool, np.bool_)) and bool(handle.attrs["git_dirty"]) is True
        assert handle.attrs["git_commit"] == sha
        assert handle.attrs["mne_version"] == mne.__version__

    # Outside any git repository: git_commit is None (or "" for HDF5) and git_dirty is omitted.
    assert runtime_provenance(repo_dir=tmp_path) == {"git_commit": None}
    assert runtime_provenance(repo_dir=tmp_path, hdf5=True) == {"git_commit": ""}
    assert runtime_provenance(packages=("mne",), repo_dir=tmp_path, hdf5=True) == {
        "git_commit": "",
        "mne_version": mne.__version__,
    }

    for removed in (
        "git_provenance",
        "provenance_metadata",
        "package_provenance",
        "collect_step_git",
        "runtime_versions",
    ):
        assert not hasattr(provenance_io, removed)


def test_write_step_provenance_records_git_and_versions(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    sha, _ = _init_git_repo(repo)
    monkeypatch.setattr(provenance_io, "REPO_ROOT", repo)

    bids_root = tmp_path / "BIDS"
    out_root = bids_root / "derivatives" / "state_space"
    cfg = StateSpaceConfig(bids_root=bids_root, behavior_root=bids_root, output_root=out_root)
    env_at_start = runtime_provenance(packages=STATE_SPACE_PACKAGES)
    path = write_step_provenance(
        StateSpaceLayout(out_root),
        step="pca",
        config=cfg,
        config_path=None,
        elapsed_s=1.25,
        health={"n_subjects": 2},
        started_utc="2026-12-08T00:00:00+00:00",
        env_at_start=env_at_start,
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["step"] == "pca"
    assert payload["git"] == {"git_commit": sha, "git_dirty": False}
    assert payload["versions"] == env_at_start["versions"]
    assert payload["health"] == {"n_subjects": 2}


def test_resolve_subjects_uses_staged_subjects(tmp_path):
    assert not hasattr(DerivativeLayout, "band_power_subjects")
    with pytest.raises(FileNotFoundError):
        resolve_subjects(tmp_path)
    with pytest.raises(ValueError):
        resolve_subjects(tmp_path, subjects=[])

    for rel in ("sub-H02/meg", "sub-H01/meg", "sub-emptyroom/ses-20180101/meg", "sub-group"):
        (tmp_path / rel).mkdir(parents=True)
    assert resolve_subjects(tmp_path) == ["H01", "H02"]
    assert resolve_subjects(tmp_path, subjects=["H02", "H01"]) == ["H02", "H01"]
