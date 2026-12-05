"""Provenance metadata across every source-space output writer.

Checks that power parts (minimum-norm and LCMV), merged power, condition and
quintile means (regional and fsaverage), evoked responses (regional, fsaverage,
and sidecar), and leakage records and summaries all store ``git_commit`` and
``mne_version`` through the shared :func:`provenance_metadata` helper, and that
writing provenance leaves every output array byte-identical.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import h5py
import mne
import numpy as np
import pandas as pd
import scipy.sparse as sparse

from meg_tokens.core import ProjectConfig, RunSpec
from meg_tokens.io import DerivativeLayout, sidecar_path
from meg_tokens.meg import band_power as bp_domain
from meg_tokens.meg import sources as sources_domain
from meg_tokens.meg.preprocessing import stream_paths
from meg_tokens.meg.sources import VOLUME_LABELS, provenance_metadata, rebuild_metadata


def _read_h5_datasets(path: Path) -> dict[str, tuple[np.dtype, tuple[int, ...], bytes]]:
    datasets: dict[str, tuple[np.dtype, tuple[int, ...], bytes]] = {}
    with h5py.File(path, "r") as handle:
        def visit(name: str, obj: h5py.HLObject) -> None:
            if isinstance(obj, h5py.Dataset):
                arr = obj[:]
                datasets[name] = (arr.dtype, arr.shape, arr.tobytes())

        handle.visititems(visit)
    return datasets


def _assert_h5_provenance_and_byte_identical(with_prov: Path, without_prov: Path) -> None:
    expected = provenance_metadata(hdf5=True)
    with h5py.File(with_prov, "r") as h_with, h5py.File(without_prov, "r") as h_without:
        for key, value in expected.items():
            if isinstance(value, bool):
                assert isinstance(h_with.attrs[key], (bool, np.bool_))
                assert bool(h_with.attrs[key]) is value
            else:
                assert h_with.attrs[key] == value
            assert key not in h_without.attrs
    assert _read_h5_datasets(with_prov) == _read_h5_datasets(without_prov)


def _assert_json_provenance_and_identical(with_prov: dict, without_prov: dict) -> None:
    expected = provenance_metadata()
    for key, value in expected.items():
        assert with_prov[key] == value
        assert key not in without_prov
    stripped = {k: v for k, v in with_prov.items() if k not in expected}
    assert stripped == without_prov


def _make_raw_and_epochs(layout: DerivativeLayout, run: RunSpec, *, stream: str = "dss", lock: str = "go"):
    sfreq = 200.0
    n_times = int(sfreq * 10)
    rng = np.random.default_rng(7)
    info = mne.create_info(["M1", "M2"], sfreq, ["mag", "mag"])
    raw = mne.io.RawArray(rng.standard_normal((2, n_times)) * 1e-12, info, verbose=False)
    paths = stream_paths(layout, run.subject, run.condition, run.run, stream)
    paths["cleaned"].parent.mkdir(parents=True, exist_ok=True)
    raw.save(paths["cleaned"], overwrite=True, verbose=False)
    mne.io.RawArray(np.zeros((2, n_times)), info, verbose=False).save(paths["artifact"], overwrite=True, verbose=False)
    paths["sidecar"].write_text(json.dumps({"rank": 2}), encoding="utf-8")

    events = np.array([[600, 0, 1], [1200, 0, 1]], dtype=int)
    metadata = pd.DataFrame({
        "condition": [run.condition, run.condition],
        "trial_class_name": ["easy", "ambiguous"],
        "choice_side": [1.0, 2.0],
        "nTrialIndex": [1, 2],
        "dt_ms": [500.0, 700.0],
    })
    epochs = mne.Epochs(
        raw, events, tmin=-0.2, tmax=0.2, baseline=None, metadata=metadata, preload=True, verbose=False,
    )
    ep_path = layout.epochs(subject=run.subject, run=run.run, condition=run.condition, alignment=lock, stream=stream)
    ep_path.parent.mkdir(parents=True, exist_ok=True)
    epochs.save(ep_path, overwrite=True, verbose=False)
    ep_path.with_suffix(".json").write_text(json.dumps({"n_epochs": len(epochs)}), encoding="utf-8")
    return raw, epochs


def test_provenance_metadata_matches_rebuild_metadata_and_handles_missing_git(tmp_path, monkeypatch):
    prov = provenance_metadata()
    reb = rebuild_metadata()
    assert prov["mne_version"] == mne.__version__
    assert isinstance(prov["git_commit"], str) and len(prov["git_commit"]) == 40
    int(prov["git_commit"], 16)
    assert isinstance(prov["git_dirty"], bool)
    assert prov["git_commit"] == reb["git_commit"]
    assert prov["git_dirty"] is reb["git_dirty"]
    assert prov["mne_version"] == reb["mne_version"]
    assert set(prov) == {"git_commit", "git_dirty", "mne_version"}
    assert set(reb) == {"gain_fix", "bem_layers", "git_commit", "git_dirty", "mne_version"}

    monkeypatch.setattr(sources_domain, "_git_commit", lambda: None)
    assert provenance_metadata() == {"git_commit": None, "mne_version": mne.__version__}
    assert provenance_metadata(hdf5=True) == {"git_commit": "", "mne_version": mne.__version__}

    monkeypatch.undo()
    monkeypatch.setattr(sources_domain, "_GIT_DIR", tmp_path)
    assert provenance_metadata() == {"git_commit": None, "mne_version": mne.__version__}
    assert provenance_metadata(hdf5=True) == {"git_commit": "", "mne_version": mne.__version__}


def test_provenance_metadata_reports_clean_and_dirty_in_temporary_git_repo(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    run_git = lambda *args: subprocess.run(
        ["git", *args], cwd=repo, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    run_git("init")
    run_git("config", "user.name", "Test User")
    run_git("config", "user.email", "test@example.com")
    tracked = repo / "tracked.txt"
    tracked.write_text("initial\n", encoding="utf-8")
    run_git("add", "tracked.txt")
    run_git("commit", "-m", "initial commit")
    expected_sha = run_git("rev-parse", "HEAD").stdout.strip()
    assert len(expected_sha) == 40

    monkeypatch.setattr(sources_domain, "_GIT_DIR", repo)

    # Clean tree: 40-character commit and git_dirty=False
    clean = provenance_metadata()
    assert clean == {"git_commit": expected_sha, "git_dirty": False, "mne_version": mne.__version__}

    # Untracked file is ignored by --untracked-files=no
    (repo / "untracked.txt").write_text("scratch\n", encoding="utf-8")
    assert provenance_metadata()["git_dirty"] is False

    # Modified tracked file flips git_dirty to True (stored as bool in HDF5 attrs)
    tracked.write_text("modified\n", encoding="utf-8")
    dirty = provenance_metadata()
    assert dirty == {"git_commit": expected_sha, "git_dirty": True, "mne_version": mne.__version__}
    dirty_h5 = provenance_metadata(hdf5=True)
    assert dirty_h5["git_dirty"] is True
    h5_path = tmp_path / "probe.h5"
    with h5py.File(h5_path, "w") as handle:
        handle.attrs.update(dirty_h5)
    with h5py.File(h5_path, "r") as handle:
        assert isinstance(handle.attrs["git_dirty"], (bool, np.bool_))
        assert bool(handle.attrs["git_dirty"]) is True
        assert handle.attrs["git_commit"] == expected_sha


def test_band_power_run_writes_provenance_with_byte_identical_data(tmp_path, monkeypatch):
    import meg_tokens.workflows.band_power as wf

    project = ProjectConfig(data_root=tmp_path, subjects_dir=tmp_path)
    layout = DerivativeLayout(project.bids_root, task=project.task)
    run = RunSpec(subject="H01", run="1", condition="Fast")
    _make_raw_and_epochs(layout, run, stream="dss", lock="go")

    inv_path = layout.inverse(subject="H01", run="1", condition="Fast", stream="dss")
    inv_path.parent.mkdir(parents=True, exist_ok=True)
    inv_path.write_bytes(b"fake")
    sidecar_path(inv_path).write_text(json.dumps(rebuild_metadata()), encoding="utf-8")

    fake_src = [{"subject_his_id": "H01", "nuse": 2}, {"subject_his_id": "H01", "nuse": 1}, {"nuse": 1}]
    labels = [SimpleNamespace(name="L_A"), SimpleNamespace(name="R_A")]
    n_total = len(labels) + len(VOLUME_LABELS)
    avg_mat = sparse.csr_matrix(np.vstack([
        np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.5, 0.5, 0.0]]),
        np.tile(np.array([[0.0, 0.0, 0.0, 1.0]]), (len(VOLUME_LABELS), 1)),
    ]))
    counts = np.ones(n_total, dtype=int)
    morph = SimpleNamespace(
        vertices_to=[np.array([0, 1]), np.array([0])],
        morph_mat=sparse.csr_matrix(np.eye(3)),
    )
    kernel = np.array([
        [1.0, 0.2], [0.3, 1.0], [0.5, 0.5],
        [0.4, 0.1], [0.1, 0.4], [0.2, 0.3],
    ])

    monkeypatch.setattr(mne.minimum_norm, "read_inverse_operator", lambda path, verbose=False: {"src": fake_src})
    monkeypatch.setattr(wf, "morph_map", lambda anatomy, subjects_dir: tmp_path / "morph.fif")
    monkeypatch.setattr(wf, "hcp_labels", lambda anatomy, subjects_dir: labels)
    monkeypatch.setattr(wf, "deep_structures", lambda src, subjects_dir: {name: np.array([0]) for name in VOLUME_LABELS})
    monkeypatch.setattr(wf, "averaging_matrix", lambda src, lbls, structs: (avg_mat, counts))
    monkeypatch.setattr(wf, "fsaverage_morph", lambda src, subjects_dir: morph)
    monkeypatch.setattr(wf, "inverse_matrix", lambda info, inv: (["M1", "M2"], kernel, 3, 1))
    monkeypatch.setattr(wf, "window", lambda sfreq, lock: np.arange(-10, 11))

    out_with, fs_with = tmp_path / "out_with", tmp_path / "fs_with"
    out_without, fs_without = tmp_path / "out_without", tmp_path / "fs_without"

    res_with = wf.band_power_run(
        project, run, stream="dss", bands=("alpha",), locks=("go",),
        source_root=project.bids_root, output_root=out_with, fsaverage_root=fs_with,
    )
    monkeypatch.setattr(wf, "provenance_metadata", lambda **_: {})
    res_without = wf.band_power_run(
        project, run, stream="dss", bands=("alpha",), locks=("go",),
        source_root=project.bids_root, output_root=out_without, fsaverage_root=fs_without,
    )

    assert len(res_with.outputs) == 2
    for p_with, p_without in zip(res_with.outputs, res_without.outputs):
        _assert_h5_provenance_and_byte_identical(p_with, p_without)


def test_beamformer_run_part_writes_provenance_with_byte_identical_data(tmp_path, monkeypatch):
    import meg_tokens.workflows.beamformer_power as wf

    project = ProjectConfig(data_root=tmp_path, subjects_dir=tmp_path)
    layout = DerivativeLayout(project.bids_root, task=project.task)
    run = RunSpec(subject="H01", run="1", condition="Fast")
    raw, _ = _make_raw_and_epochs(layout, run, stream="dss", lock="go")

    cov_path = layout.band_noise_cov(subject="H01", band="beta")
    cov_path.parent.mkdir(parents=True, exist_ok=True)
    cov_path.write_bytes(b"fake")
    sidecar_path(cov_path).write_text(json.dumps(rebuild_metadata()), encoding="utf-8")

    fwd_path = layout.forward(subject="H01", run="1", condition="Fast")
    fwd_path.parent.mkdir(parents=True, exist_ok=True)
    fwd_path.write_bytes(b"fake")
    sidecar_path(fwd_path).write_text(json.dumps(rebuild_metadata()), encoding="utf-8")

    fake_src = [{"subject_his_id": "H01", "nuse": 2}, {"subject_his_id": "H01", "nuse": 1}, {"nuse": 1}]
    labels = [SimpleNamespace(name="L_A"), SimpleNamespace(name="R_A")]
    n_total = len(labels) + len(VOLUME_LABELS)
    avg_mat = sparse.csr_matrix(np.vstack([
        np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.5, 0.5, 0.0]]),
        np.tile(np.array([[0.0, 0.0, 0.0, 1.0]]), (len(VOLUME_LABELS), 1)),
    ]))
    counts = np.ones(n_total, dtype=int)
    weights = np.array([[1.0, 0.2], [0.3, 1.0], [0.5, 0.5], [0.4, 0.1]], dtype=np.float64)
    dummy_cov = mne.Covariance(np.eye(2), ["M1", "M2"], [], [], 100, verbose=False)

    monkeypatch.setattr(mne, "read_cov", lambda path, verbose=False: dummy_cov)
    monkeypatch.setattr(mne, "read_forward_solution", lambda path, verbose=False: {"src": fake_src})
    monkeypatch.setattr(wf, "cleaning_operator", lambda r, a, rank: (np.eye(2), {}))
    monkeypatch.setattr(wf, "beamformer", lambda *a, **kw: {"ch_names": ["M1", "M2"]})
    monkeypatch.setattr(wf, "whitened_spectrum_metrics", lambda *a, **kw: {"loading_over_median_kept": 0.05})
    monkeypatch.setattr(wf, "beamformer_matrix", lambda info, filters, names: (weights, 0.0))
    monkeypatch.setattr(wf, "morph_map", lambda anatomy, subjects_dir: tmp_path / "morph.fif")
    monkeypatch.setattr(wf, "hcp_labels", lambda anatomy, subjects_dir: labels)
    monkeypatch.setattr(wf, "deep_structures", lambda src, subjects_dir: {name: np.array([0]) for name in VOLUME_LABELS})
    monkeypatch.setattr(wf, "averaging_matrix", lambda src, lbls, structs: (avg_mat, counts))
    monkeypatch.setattr(wf, "window", lambda sfreq, lock: np.arange(-10, 11))

    p_with = wf.run_part(
        project, run, stream="dss", band="beta", shared=dummy_cov, locks=("go",),
        source_root=project.bids_root, output_root=tmp_path / "out_with",
    )
    monkeypatch.setattr(wf, "provenance_metadata", lambda **_: {})
    p_without = wf.run_part(
        project, run, stream="dss", band="beta", shared=dummy_cov, locks=("go",),
        source_root=project.bids_root, output_root=tmp_path / "out_without",
    )

    assert p_with is not None and p_without is not None
    _assert_h5_provenance_and_byte_identical(p_with, p_without)


def test_band_power_merge_writes_provenance_with_byte_identical_data(tmp_path, monkeypatch):
    import meg_tokens.workflows.band_power as wf

    project = ProjectConfig(data_root=tmp_path, subjects_dir=tmp_path)
    layout = DerivativeLayout(project.bids_root, task=project.task)
    run = RunSpec(subject="H01", run="1", condition="Fast")
    _, epochs = _make_raw_and_epochs(layout, run, stream="dss", lock="go")

    rng = np.random.default_rng(11)
    times = np.array([-0.2, -0.1, 0.0, 0.1])
    sources = np.array([b"L_A", b"R_A"], dtype="S")
    n_sources = np.array([10, 12], dtype=int)

    out_with = tmp_path / "out_with"
    out_without = tmp_path / "out_without"
    for root in (out_with, out_without):
        dest = DerivativeLayout(root, task=project.task)
        for band_i, band in enumerate(bp_domain.BANDS):
            part = dest.band_power_part(
                subject="H01", run="1", condition="Fast", stream="dss", band=band, space=bp_domain.PARCELLATION,
            )
            part.parent.mkdir(parents=True, exist_ok=True)
            data = (band_i + 1 + rng.random((len(epochs), 2, times.size))).astype(np.float32)
            with h5py.File(part, "w") as handle:
                handle.attrs.update({"sfreq": 200.0, "method": "sLORETA"})
                handle.create_dataset("sources", data=sources)
                handle.create_dataset("n_sources", data=n_sources)
                handle.create_dataset("go/power", data=data)
                handle.create_dataset("go/times", data=times)
        # Re-seed so both roots receive identical input parts
        rng = np.random.default_rng(11)

    res_with = wf.band_power_merge(project, "H01", stream="dss", locks=("go",), output_root=out_with)
    monkeypatch.setattr(wf, "provenance_metadata", lambda **_: {})
    res_without = wf.band_power_merge(project, "H01", stream="dss", locks=("go",), output_root=out_without)

    h5_with = [p for p in res_with.outputs if p.suffix == ".h5"][0]
    h5_without = [p for p in res_without.outputs if p.suffix == ".h5"][0]
    _assert_h5_provenance_and_byte_identical(h5_with, h5_without)
    _assert_json_provenance_and_identical(
        json.loads(sidecar_path(h5_with).read_text(encoding="utf-8")),
        json.loads(sidecar_path(h5_without).read_text(encoding="utf-8")),
    )


def test_band_power_means_and_fsaverage_write_provenance_with_byte_identical_data(tmp_path, monkeypatch):
    import meg_tokens.workflows.band_power as wf

    monkeypatch.setattr(bp_domain, "fsaverage_vertices", lambda subjects_dir: [np.array([0, 1]), np.array([0])])
    project = ProjectConfig(data_root=tmp_path, subjects_dir=tmp_path)
    layout = DerivativeLayout(project.bids_root, task=project.task)
    fsaverage_in = tmp_path / "fsaverage_in"
    rng = np.random.default_rng(3)
    times = np.array([-0.4, -0.2, 0.0, 0.2])
    go = pd.DataFrame({
        "condition": ["Fast"] * 10 + ["Slow"] * 10,
        "run": [1] * 20,
        "nTrialIndex": list(range(1, 11)) * 2,
        "trial_class_name": ["easy", "ambiguous"] * 10,
        "choice_side": [1.0] * 20,
        "dt_ms": rng.permutation(np.arange(20.0)),
    })
    power = rng.lognormal(size=(len(go), 1, 3, times.size)).astype(np.float32)
    power[0, 0, 1, 2] = np.nan

    for root in (tmp_path / "reg_with", tmp_path / "reg_without"):
        dest = DerivativeLayout(root, task=project.task)
        path = dest.band_power(subject="H01", stream="dss", lock="go", space=bp_domain.PARCELLATION)
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as handle:
            handle["power"] = power
            handle["times"] = times
            handle["bands"] = np.array([b"alpha"])
            for key in ("band_edges_hz", "sources", "n_sources"):
                handle[key] = np.arange(3)
        go.to_csv(dest.band_power_trials(subject="H01", stream="dss", lock="go"), sep="\t", index=False)

    # Also write trials in project root and fsaverage parts under fsaverage_in
    trials_path = layout.band_power_trials(subject="H01", stream="dss", lock="go")
    trials_path.parent.mkdir(parents=True, exist_ok=True)
    go.to_csv(trials_path, sep="\t", index=False)
    for condition in ("Fast", "Slow"):
        rows = np.flatnonzero(go["condition"] == condition)
        part = DerivativeLayout(fsaverage_in, task=project.task).band_power_part(
            subject="H01", run="1", condition=condition, stream="dss", band="alpha", space="fsaverage",
        )
        part.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(part, "w") as handle:
            handle["go/power"] = power[rows, 0]
            handle["go/times"] = times

    reg_with = wf.band_power_means(project, "H01", stream="dss", locks=("go",), output_root=tmp_path / "reg_with")
    fs_with = wf.band_power_means_fsaverage(
        project, "H01", stream="dss", band="alpha", locks=("go",),
        fsaverage_root=fsaverage_in, output_root=tmp_path / "fs_with",
    )
    monkeypatch.setattr(wf, "provenance_metadata", lambda **_: {})
    reg_without = wf.band_power_means(project, "H01", stream="dss", locks=("go",), output_root=tmp_path / "reg_without")
    fs_without = wf.band_power_means_fsaverage(
        project, "H01", stream="dss", band="alpha", locks=("go",),
        fsaverage_root=fsaverage_in, output_root=tmp_path / "fs_without",
    )

    _assert_h5_provenance_and_byte_identical(reg_with.outputs[0], reg_without.outputs[0])
    _assert_h5_provenance_and_byte_identical(fs_with.outputs[0], fs_without.outputs[0])


def test_evoked_subject_writes_provenance_with_byte_identical_data(tmp_path, monkeypatch):
    import meg_tokens.workflows.evoked as wf

    project = ProjectConfig(data_root=tmp_path, subjects_dir=tmp_path)
    layout = DerivativeLayout(project.bids_root, task=project.task)
    run = RunSpec(subject="H01", run="1", condition="Fast")
    _, epochs = _make_raw_and_epochs(layout, run, stream="dss", lock="go")

    inv_path = layout.inverse(subject="H01", run="1", condition="Fast", stream="dss")
    inv_path.parent.mkdir(parents=True, exist_ok=True)
    inv_path.write_bytes(b"fake")
    sidecar_path(inv_path).write_text(json.dumps(rebuild_metadata()), encoding="utf-8")

    fake_src = [{"subject_his_id": "H01", "nuse": 2}, {"subject_his_id": "H01", "nuse": 1}, {"nuse": 1}]
    labels = [SimpleNamespace(name="L_A"), SimpleNamespace(name="R_A")]
    morph = SimpleNamespace(
        vertices_to=[np.array([0, 1]), np.array([0])],
        morph_mat=sparse.csr_matrix(np.eye(3)),
    )
    n_times = epochs.times.size

    def fake_courses(average, prepared, lbls, deep, m):
        scale = float(average.data.mean()) + 1.0
        reg = np.full((len(lbls), n_times), scale, dtype=np.float32)
        vol = np.full((len(VOLUME_LABELS), 3, n_times), scale * 0.5, dtype=np.float32)
        fsa = np.full((3, n_times), scale * 2.0, dtype=np.float32)
        return reg, vol, fsa

    monkeypatch.setattr(mne.minimum_norm, "read_inverse_operator", lambda path, verbose=False: {"src": fake_src})
    monkeypatch.setattr(mne.minimum_norm, "prepare_inverse_operator", lambda *a, **kw: "prepared")
    monkeypatch.setattr(wf, "morph_map", lambda anatomy, subjects_dir: tmp_path / "morph.fif")
    monkeypatch.setattr(wf, "hcp_labels", lambda anatomy, subjects_dir: labels)
    monkeypatch.setattr(wf, "deep_labels", lambda anatomy, subjects_dir: [])
    monkeypatch.setattr(wf, "fsaverage_morph", lambda src, subjects_dir: morph)
    monkeypatch.setattr(wf, "source_time_courses", fake_courses)

    res_with = wf.evoked_subject(
        project, "H01", stream="dss", locks=("go",),
        source_root=project.bids_root, output_root=tmp_path / "out_with",
    )
    monkeypatch.setattr(wf, "provenance_metadata", lambda **_: {})
    res_without = wf.evoked_subject(
        project, "H01", stream="dss", locks=("go",),
        source_root=project.bids_root, output_root=tmp_path / "out_without",
    )

    h5_with = [p for p in res_with.outputs if p.suffix == ".h5"]
    h5_without = [p for p in res_without.outputs if p.suffix == ".h5"]
    assert len(h5_with) == 2
    for p_with, p_without in zip(h5_with, h5_without):
        _assert_h5_provenance_and_byte_identical(p_with, p_without)
    _assert_json_provenance_and_identical(
        json.loads(sidecar_path(h5_with[0]).read_text(encoding="utf-8")),
        json.loads(sidecar_path(h5_without[0]).read_text(encoding="utf-8")),
    )


def test_leakage_recording_and_summary_write_provenance_with_identical_data(tmp_path, monkeypatch):
    import meg_tokens.workflows.leakage as wf

    project = ProjectConfig(data_root=tmp_path, subjects_dir=tmp_path)
    layout = DerivativeLayout(project.bids_root, task=project.task)
    run = RunSpec(subject="H01", run="1", condition="Fast")
    _make_raw_and_epochs(layout, run, stream="dss", lock="go")

    for path in (
        layout.forward(subject="H01", run="1", condition="Fast"),
        layout.inverse(subject="H01", run="1", condition="Fast", stream="dss"),
        layout.band_noise_cov(subject="H01", band="beta"),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fake")
        sidecar_path(path).write_text(json.dumps(rebuild_metadata()), encoding="utf-8")

    fake_src = [{"nuse": 2}, {"nuse": 1}, {"nuse": 2}]
    dummy_cov = mne.Covariance(np.eye(2), ["M1", "M2"], [], [], 100, verbose=False)
    sample_shares = {"Left-Caudate": {**{part: 0.0 for part in wf.SHARES}, "own": 0.12, "cortex": 0.88}}

    monkeypatch.setattr(mne, "read_forward_solution", lambda path, verbose=False: {"src": fake_src})
    monkeypatch.setattr(mne.minimum_norm, "read_inverse_operator", lambda path, verbose=False: {"src": fake_src})
    monkeypatch.setattr(mne, "read_cov", lambda path, verbose=False: dummy_cov)
    monkeypatch.setattr(wf, "cleaning_operator", lambda r, a, rank: (np.eye(2), {}))
    monkeypatch.setattr(wf, "deep_structures", lambda src, subjects_dir: {"Left-Caudate": np.array([0])})
    monkeypatch.setattr(wf, "deep_leakage", lambda *a, **kw: sample_shares)
    monkeypatch.setattr(wf, "beamformer", lambda *a, **kw: "filters")
    monkeypatch.setattr(wf, "beamformer_deep_leakage", lambda *a, **kw: sample_shares)

    rec_with = wf.recording(
        project, run, "dss", bands=("beta",), pooled={"beta": dummy_cov}, source_root=project.bids_root,
    )
    out_dir = tmp_path / "leakage"
    out_dir.mkdir()
    (out_dir / "leakage_H01_Fast1_dss.json").write_text(json.dumps(rec_with), encoding="utf-8")
    sum_with = wf.summary(out_dir)

    monkeypatch.setattr(wf, "provenance_metadata", lambda **_: {})
    rec_without = wf.recording(
        project, run, "dss", bands=("beta",), pooled={"beta": dummy_cov}, source_root=project.bids_root,
    )
    sum_without = wf.summary(out_dir)

    _assert_json_provenance_and_identical(rec_with, rec_without)
    _assert_json_provenance_and_identical(sum_with, sum_without)
