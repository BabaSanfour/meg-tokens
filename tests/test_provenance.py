"""Provenance metadata: 40-char git_commit, git_dirty, mne_version, and byte-identical data."""

from __future__ import annotations

import json
import subprocess

import h5py
import mne
import numpy as np
import pandas as pd

from meg_tokens.core import ProjectConfig
from meg_tokens.io import DerivativeLayout
from meg_tokens.meg import band_power as bp_domain
from meg_tokens.meg import sources as sources_domain
from meg_tokens.meg.sources import provenance_metadata, rebuild_metadata


def test_provenance_metadata_git_states(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    git = lambda *args: subprocess.run(
        ["git", *args], cwd=repo, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    git("init")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.com")
    tracked = repo / "tracked.txt"
    tracked.write_text("v1\n", encoding="utf-8")
    git("add", "tracked.txt")
    git("commit", "-m", "init")
    sha = git("rev-parse", "HEAD").stdout.strip()
    assert len(sha) == 40

    monkeypatch.setattr(sources_domain, "_GIT_DIR", repo)
    assert provenance_metadata() == {"git_commit": sha, "git_dirty": False, "mne_version": mne.__version__}
    assert rebuild_metadata() == {
        "gain_fix": True, "bem_layers": 1, "git_commit": sha, "git_dirty": False, "mne_version": mne.__version__,
    }

    (repo / "untracked.txt").write_text("ignored\n", encoding="utf-8")
    assert provenance_metadata()["git_dirty"] is False

    tracked.write_text("v2\n", encoding="utf-8")
    assert provenance_metadata()["git_dirty"] is True
    h5_probe = tmp_path / "probe.h5"
    with h5py.File(h5_probe, "w") as handle:
        handle.attrs.update(provenance_metadata(hdf5=True))
    with h5py.File(h5_probe, "r") as handle:
        assert isinstance(handle.attrs["git_dirty"], (bool, np.bool_)) and bool(handle.attrs["git_dirty"]) is True
        assert handle.attrs["git_commit"] == sha

    monkeypatch.setattr(sources_domain, "_GIT_DIR", tmp_path)
    assert provenance_metadata() == {"git_commit": None, "mne_version": mne.__version__}
    assert provenance_metadata(hdf5=True) == {"git_commit": "", "mne_version": mne.__version__}


def test_band_power_means_writes_provenance_with_byte_identical_data(tmp_path, monkeypatch):
    import meg_tokens.workflows.band_power as wf

    project = ProjectConfig(data_root=tmp_path, subjects_dir=tmp_path)
    rng = np.random.default_rng(3)
    times = np.array([-0.4, -0.2, 0.0, 0.2])
    go = pd.DataFrame({
        "condition": ["Fast"] * 10 + ["Slow"] * 10, "run": [1] * 20, "nTrialIndex": list(range(1, 11)) * 2,
        "trial_class_name": ["easy", "ambiguous"] * 10, "choice_side": [1.0] * 20, "dt_ms": rng.permutation(20).astype(float),
    })
    power = rng.lognormal(size=(len(go), 1, 3, times.size)).astype(np.float32)
    power[0, 0, 1, 2] = np.nan
    for root in (tmp_path / "with_prov", tmp_path / "without_prov"):
        dest = DerivativeLayout(root, task=project.task)
        path = dest.band_power(subject="H01", stream="dss", lock="go", space=bp_domain.PARCELLATION)
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as handle:
            handle["power"], handle["times"], handle["bands"] = power, times, np.array([b"alpha"])
            for key in ("band_edges_hz", "sources", "n_sources"):
                handle[key] = np.arange(3)
        go.to_csv(dest.band_power_trials(subject="H01", stream="dss", lock="go"), sep="\t", index=False)

    expected = provenance_metadata(hdf5=True)
    p_with = wf.band_power_means(project, "H01", stream="dss", locks=("go",), output_root=tmp_path / "with_prov").outputs[0]
    monkeypatch.setattr(wf, "provenance_metadata", lambda **_: {})
    p_without = wf.band_power_means(project, "H01", stream="dss", locks=("go",), output_root=tmp_path / "without_prov").outputs[0]

    with h5py.File(p_with, "r") as hw, h5py.File(p_without, "r") as hwo:
        assert hw.attrs["git_commit"] == expected["git_commit"] and len(hw.attrs["git_commit"]) == 40
        assert isinstance(hw.attrs["git_dirty"], (bool, np.bool_)) and bool(hw.attrs["git_dirty"]) is expected["git_dirty"]
        assert hw.attrs["mne_version"] == mne.__version__
        assert "git_commit" not in hwo.attrs and set(hw) == set(hwo)
        for key in hw:
            a, b = hw[key][:], hwo[key][:]
            assert (a.dtype, a.shape, a.tobytes()) == (b.dtype, b.shape, b.tobytes())


def test_leakage_summary_and_all_writers_use_shared_provenance_helper(tmp_path, monkeypatch):
    import meg_tokens.workflows.band_power as bp_wf
    import meg_tokens.workflows.beamformer_power as bf_wf
    import meg_tokens.workflows.evoked as ev_wf
    import meg_tokens.workflows.leakage as lk_wf

    for mod in (bp_wf, bf_wf, ev_wf, lk_wf):
        assert mod.provenance_metadata is provenance_metadata

    shares = {"Left-Caudate": {**{part: 0.0 for part in lk_wf.SHARES}, "own": 0.12, "cortex": 0.88}}
    record = {"subject": "H01", "condition": "Fast", "run": "1", "stream": "dss",
              "sloreta": shares, "lcmv": {"beta": {"pooled": shares}}}
    (tmp_path / "leakage_H01_Fast1_dss.json").write_text(json.dumps(record), encoding="utf-8")
    with_prov = lk_wf.summary(tmp_path)
    monkeypatch.setattr(lk_wf, "provenance_metadata", lambda **_: {})
    without_prov = lk_wf.summary(tmp_path)
    expected = provenance_metadata()
    for key, value in expected.items():
        assert with_prov[key] == value and key not in without_prov
    assert {k: v for k, v in with_prov.items() if k not in expected} == without_prov
