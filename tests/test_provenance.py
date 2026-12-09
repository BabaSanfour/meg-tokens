"""Provenance metadata via ``runtime_provenance`` and staged subject resolution."""

from __future__ import annotations

import json

import pytest

from meg_tokens.core import StateSpaceConfig
from meg_tokens.core.constants import EMPTYROOM_SUBJECT
from meg_tokens.io import StateSpaceLayout, provenance as provenance_io
from meg_tokens.io.provenance import (
    STATE_SPACE_PACKAGES,
    runtime_provenance,
    write_step_provenance,
)
from meg_tokens.meg.meg_bids import resolve_subjects


def test_runtime_provenance_flattens_environment_for_hdf5(monkeypatch):
    sha = "b" * 40
    env = {
        "git_hash": sha,
        "git_dirty": True,
        "python_version": "3.12.0",
        "versions": {
            "mne-bids": "0.21.0",
            "no-pkg": "Unknown",
        },
    }
    monkeypatch.setattr(provenance_io, "get_environment_info", lambda **_: env)
    assert runtime_provenance(packages=("mne-bids", "no-pkg"), hdf5=True) == {
        "git_commit": sha,
        "git_dirty": True,
        "mne_bids_version": "0.21.0",
        "no_pkg_version": "",
    }
    env.update(git_hash="Unknown", git_dirty=None)
    assert runtime_provenance(packages=("mne-bids",), hdf5=True) == {
        "git_commit": "",
        "mne_bids_version": "0.21.0",
    }


def test_write_step_provenance_records_git_and_versions(tmp_path, monkeypatch):
    sha = "a" * 40
    fake_versions = {pkg: "1.0" for pkg in STATE_SPACE_PACKAGES}
    env_info = {
        "git_hash": sha,
        "git_dirty": False,
        "python_version": "3.12.0",
        "versions": fake_versions,
    }
    monkeypatch.setattr(provenance_io, "get_environment_info", lambda **_: env_info)
    assert "mne-bids" in STATE_SPACE_PACKAGES
    bids = tmp_path / "BIDS"
    out_root = bids / "derivatives" / "state_space"
    cfg = StateSpaceConfig(bids_root=bids, behavior_root=bids, output_root=out_root)
    env = runtime_provenance(packages=STATE_SPACE_PACKAGES)
    path = write_step_provenance(
        StateSpaceLayout(out_root),
        step="pca",
        config=cfg,
        config_path=None,
        elapsed_s=1.25,
        health={"n_subjects": 2},
        started_utc="2026-12-08T00:00:00+00:00",
        env_at_start=env,
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["step"] == "pca"
    assert payload["git"] == {"git_commit": sha, "git_dirty": False}
    assert payload["versions"] == {"python": "3.12.0", **fake_versions}
    assert payload["health"] == {"n_subjects": 2}


def test_resolve_subjects_uses_staged_subjects(tmp_path):
    with pytest.raises(FileNotFoundError):
        resolve_subjects(tmp_path)
    with pytest.raises(ValueError):
        resolve_subjects(tmp_path, subjects=[])
    er = f"sub-{EMPTYROOM_SUBJECT}"
    for rel in (
        "sub-H02/meg/sub-H02_task-tokens_acq-fast_run-1_meg.json",
        "sub-H01/meg/sub-H01_task-tokens_acq-fast_run-1_meg.json",
        "sub-H99/beh/sub-H99_task-tokens_beh.tsv",
        f"{er}/ses-20180101/meg/{er}_ses-20180101_task-noise_meg.json",
        "derivatives/sub-group/meg/sub-group_task-tokens_desc-cleaning_checks.h5",
    ):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")
    assert resolve_subjects(tmp_path) == ["H01", "H02"]
    assert resolve_subjects(tmp_path, subjects=["H02", "H01"]) == ["H02", "H01"]
