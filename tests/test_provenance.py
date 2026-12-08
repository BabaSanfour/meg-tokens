"""Provenance metadata: 40-char git_commit, git_dirty, and mne_version."""

from __future__ import annotations

import subprocess

import h5py
import mne
import numpy as np

from meg_tokens.io import provenance as provenance_io
from meg_tokens.io.provenance import package_provenance, provenance_metadata


def test_provenance_metadata_git_states(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args], cwd=repo, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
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

    monkeypatch.setattr(provenance_io, "REPO_ROOT", repo)
    assert provenance_metadata() == {"git_commit": sha, "git_dirty": False, "mne_version": mne.__version__}

    (repo / "untracked.txt").write_text("ignored\n", encoding="utf-8")
    assert provenance_metadata()["git_dirty"] is False

    tracked.write_text("modified\n", encoding="utf-8")
    assert provenance_metadata()["git_dirty"] is True
    h5_probe = tmp_path / "probe.h5"
    with h5py.File(h5_probe, "w") as handle:
        handle.attrs.update(provenance_metadata(hdf5=True))
    with h5py.File(h5_probe, "r") as handle:
        assert isinstance(handle.attrs["git_dirty"], (bool, np.bool_)) and bool(handle.attrs["git_dirty"]) is True
        assert handle.attrs["git_commit"] == sha

    monkeypatch.setattr(provenance_io, "REPO_ROOT", tmp_path)
    assert provenance_metadata() == {"git_commit": None, "mne_version": mne.__version__}
    assert provenance_metadata(hdf5=True) == {"git_commit": "", "mne_version": mne.__version__}


def test_package_provenance_rejects_nested_directory(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "tracked.txt").write_text("initial\n", encoding="utf-8")
    for args in (
        ("init",),
        ("config", "user.name", "Test"),
        ("config", "user.email", "test@example.com"),
        ("add", "tracked.txt"),
        ("commit", "-m", "init"),
    ):
        subprocess.run(["git", *args], cwd=repo, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()

    assert package_provenance("not-installed-dist", repo)["commit"] == sha

    nested = repo / ".venv" / "site-packages"
    nested.mkdir(parents=True)
    info = package_provenance("not-installed-dist", nested)
    assert info["commit"] is None
    assert "not a git checkout root" in info["reason"]
