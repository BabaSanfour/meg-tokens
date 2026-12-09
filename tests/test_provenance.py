"""Provenance metadata via ``runtime_provenance`` and staged subject resolution."""

from __future__ import annotations

import json
import platform
from subprocess import DEVNULL, check_output

import h5py
import mne
import numpy as np
import pytest

from meg_tokens.core import StateSpaceConfig
from meg_tokens.core.constants import EMPTYROOM_SUBJECT
from meg_tokens.io import StateSpaceLayout
from meg_tokens.io import provenance as provenance_io
from meg_tokens.io.provenance import STATE_SPACE_PACKAGES, runtime_provenance, write_step_provenance
from meg_tokens.meg.meg_bids import resolve_subjects


@pytest.fixture
def git_repo(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args: str) -> str:
        return check_output(["git", *args], cwd=repo, stderr=DEVNULL, text=True).strip()

    for args in (("init",), ("config", "user.name", "T"), ("config", "user.email", "t@e.co")):
        git(*args)
    tracked = repo / "tracked.txt"
    tracked.write_text("initial\n", encoding="utf-8")
    git("add", "tracked.txt")
    git("commit", "-m", "init")
    sha = git("rev-parse", "HEAD")
    monkeypatch.setattr(provenance_io, "REPO_ROOT", repo)
    return sha, tracked


def test_runtime_provenance_git_states_and_packages(tmp_path, git_repo):
    sha, tracked = git_repo
    assert len(sha) == 40 and runtime_provenance() == {"git_commit": sha, "git_dirty": False}
    ver = {"python": platform.python_version(), "mne": mne.__version__, "no-pkg": None}
    assert runtime_provenance(packages=("mne", "no-pkg")) == {
        "git_commit": sha, "git_dirty": False, "versions": ver,
    }

    tracked.write_text("modified\n", encoding="utf-8")
    assert runtime_provenance()["git_dirty"] is True
    h5_meta = runtime_provenance(packages=("mne", "no-pkg"), hdf5=True)
    assert h5_meta == {
        "git_commit": sha, "git_dirty": True, "mne_version": mne.__version__, "no_pkg_version": "",
    }
    with h5py.File(tmp_path / "probe.h5", "w") as h:
        h.attrs.update(h5_meta)
    with h5py.File(tmp_path / "probe.h5", "r") as h:
        assert isinstance(h.attrs["git_dirty"], (bool, np.bool_)) and bool(h.attrs["git_dirty"])
        assert h.attrs["git_commit"] == sha and h.attrs["mne_version"] == mne.__version__

    assert runtime_provenance(repo_dir=tmp_path) == {"git_commit": None}
    assert runtime_provenance(repo_dir=tmp_path, hdf5=True) == {"git_commit": ""}
    got = runtime_provenance(packages=("mne",), repo_dir=tmp_path, hdf5=True)
    assert got == {"git_commit": "", "mne_version": mne.__version__}


def test_write_step_provenance_records_git_and_versions(tmp_path, git_repo):
    sha, _ = git_repo
    bids = tmp_path / "BIDS"
    out_root = bids / "derivatives" / "state_space"
    cfg = StateSpaceConfig(bids_root=bids, behavior_root=bids, output_root=out_root)
    env = runtime_provenance(packages=STATE_SPACE_PACKAGES)
    path = write_step_provenance(
        StateSpaceLayout(out_root), step="pca", config=cfg, config_path=None, elapsed_s=1.25,
        health={"n_subjects": 2}, started_utc="2026-12-08T00:00:00+00:00", env_at_start=env,
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["step"] == "pca" and payload["git"] == {"git_commit": sha, "git_dirty": False}
    assert payload["versions"] == env["versions"] and payload["health"] == {"n_subjects": 2}


def test_resolve_subjects_uses_staged_subjects(tmp_path):
    with pytest.raises(FileNotFoundError):
        resolve_subjects(tmp_path)
    with pytest.raises(ValueError):
        resolve_subjects(tmp_path, subjects=[])
    er = f"sub-{EMPTYROOM_SUBJECT}"
    for rel in (
        "sub-H02/meg/sub-H02_task-tokens_acq-fast_run-1_meg.json",
        "sub-H01/meg/sub-H01_task-tokens_acq-fast_run-1_meg.json",
        f"{er}/ses-20180101/meg/{er}_ses-20180101_task-noise_meg.json",
        "derivatives/sub-group/meg/sub-group_task-tokens_desc-cleaning_checks.h5",
    ):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")
    assert resolve_subjects(tmp_path) == ["H01", "H02"]
    assert resolve_subjects(tmp_path, subjects=["H02", "H01"]) == ["H02", "H01"]
