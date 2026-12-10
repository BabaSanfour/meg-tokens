"""Shared fixtures for the test suite.

The real-data fixtures read ``data_root`` from this checkout's ``tokens.toml``
and skip where the config or data directories are absent.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from meg_tokens.core import ProjectConfig

CONFIG = Path(__file__).resolve().parents[1] / "tokens.toml"

SAMPLE_EVENTS_STR = """sTaskType: 'TokensMvt'
dDate: '2018/02/13 02:20:52.738 PM'
nInitialTime: 6232233
nTrialIndex: 1
sNeuralFilename: 'H2Slow1'
nChoiceMade: 2
nCorrectChoice: 2
nSelectedTarget: 4
nUnselectedTarget: 1
tEnterCenter: 3
tClick: 3
tGO: 1041
tExitCenter: 2484
tEnterTarget: 2484
tTrialEnd: 3676
nOutcome: 0
sTrialClass: 'x'
sTokenDirs: '221221122212211'
Tokens.Data: (
[tTime: 1260, nTokenNum: 1, nTokenDir: 2, nProb: 0.70947265625000, nTokenX: 575, nTokenY: 474],
[tTime: 1460, nTokenNum: 2, nTokenDir: 2, nProb: 0.81234567890123, nTokenX: 576, nTokenY: 475]
)
"""


@pytest.fixture(scope="session")
def project() -> ProjectConfig:
    if not CONFIG.is_file():
        pytest.skip(
            f"no {CONFIG.name}: copy config/tokens.toml.template and set data_root "
            "to run the real-data tests"
        )
    return ProjectConfig.from_toml(CONFIG)


def _present(path: Path) -> Path:
    if not path.is_dir():
        pytest.skip(f"{path} is not on this machine")
    return path


@pytest.fixture(scope="session")
def raw_data(project) -> ProjectConfig:
    """Raw CTF recordings and behavioral logs, the two sides Stage 0 matches."""
    _present(project.raw_meg_root)
    _present(project.behavior_root)
    return project


@pytest.fixture(scope="session")
def behavior_logs(project) -> Path:
    return _present(project.behavior_root)


@pytest.fixture(scope="session")
def subjects_dir(project) -> Path:
    return _present(project.subjects_dir)


@pytest.fixture(scope="session")
def matched_subject(raw_data):
    """Discover, load, and fingerprint-match one real subject, cached per (subject, date)."""
    from meg_tokens.meg.raw_staging import (
        discover_raw_sessions,
        load_behavior_runs,
        match_subject,
    )

    cache = {}

    def _match(subject: str, date: str):
        if (subject, date) not in cache:
            sessions = discover_raw_sessions(raw_data.raw_meg_root, subject)
            runs = load_behavior_runs(raw_data.behavior_root, subject)
            cache[subject, date] = {
                (r.condition, r.run): r for r in match_subject(sessions, runs, date=date)
            }
        return cache[subject, date]

    return _match


@pytest.fixture
def events_str() -> str:
    """Sample LabVIEW Events string mimicking the real TDMS structure."""
    return SAMPLE_EVENTS_STR


@pytest.fixture(scope="session")
def _mag_sample_cached():
    """Magnetometer-only info, forward, and covariance from MNE's testing dataset."""
    import mne

    root = mne.datasets.testing.data_path(download=False)
    if not str(root) or not (root / "MEG" / "sample").is_dir():
        pytest.skip("MNE's testing data are not on this machine")
    sample = root / "MEG" / "sample"
    info = mne.io.read_info(sample / "sample_audvis_trunc_raw.fif", verbose=False)
    info = mne.pick_info(info, mne.pick_types(info, meg="mag", exclude=[]))
    info["bads"] = []
    with info._unlock():
        info["projs"] = []
    fwd_path = sample / "sample_audvis_trunc-meg-eeg-oct-4-fwd.fif"
    fwd = mne.pick_channels_forward(
        mne.read_forward_solution(fwd_path, verbose=False),
        info.ch_names,
        ordered=True,
        verbose=False,
    )
    cov = mne.pick_channels_cov(
        mne.read_cov(sample / "sample_audvis_trunc-cov.fif", verbose=False),
        include=info.ch_names,
        exclude=[],
        ordered=True,
    )
    cov = mne.Covariance(cov.data.copy(), list(info.ch_names), [], [], cov["nfree"])
    return info, fwd, cov


@pytest.fixture
def mag_sample(_mag_sample_cached):
    """Fresh copies of MNE's magnetometer-only sample info, forward, and covariance."""
    info, fwd, cov = _mag_sample_cached
    return info.copy(), fwd.copy(), cov.copy()


@pytest.fixture
def mixed_forward(tmp_path, mag_sample):
    """Magnetometer mixed forward (sample cortex + synthetic 2-structure volume) and its aseg."""
    import mne
    import nibabel

    info, fwd, cov = mag_sample
    lut, _ = mne.read_freesurfer_lut()
    codes = np.zeros((40, 40, 40), dtype=np.int32)
    codes[10:20, 10:20, 10:20] = lut["Brain-Stem"]
    codes[20:30, 10:20, 10:20] = lut["Left-Cerebellum-Cortex"]
    affine = np.diag([1.0, 1.0, 1.0, 1.0])
    affine[:3, 3] = -20.0
    aseg_path = tmp_path / "sample" / "mri" / "aseg.mgz"
    aseg_path.parent.mkdir(parents=True)
    nibabel.save(nibabel.MGHImage(codes, affine), aseg_path)

    vol_mri = mne.setup_volume_source_space(
        "sample",
        pos=5.0,
        mri=str(aseg_path),
        volume_label=["Brain-Stem", "Left-Cerebellum-Cortex"],
        subjects_dir=tmp_path,
        single_volume=True,
        add_interpolator=False,
        verbose=False,
    )
    vol_head = vol_mri.copy()
    vol_head._transform_to("head", fwd["mri_head_t"])

    rng = np.random.default_rng(17)
    n_vol = int(vol_head[0]["nuse"])
    n_ch = len(info.ch_names)
    fwd_mixed = fwd.copy()
    fwd_mixed["src"] = mne.SourceSpaces(
        [fwd["src"][0].copy(), fwd["src"][1].copy(), vol_head[0].copy()]
    )
    fwd_mixed["nsource"] = fwd["nsource"] + n_vol
    fwd_mixed["source_rr"] = np.vstack([fwd["source_rr"], vol_head[0]["rr"][vol_head[0]["vertno"]]])
    fwd_mixed["source_nn"] = np.vstack([fwd["source_nn"], np.tile(np.eye(3), (n_vol, 1))])
    full_gain = np.hstack(
        [
            fwd["sol"]["data"].astype(np.float64),
            float(np.std(fwd["sol"]["data"])) * rng.standard_normal((n_ch, 3 * n_vol)),
        ]
    )
    fwd_mixed["sol"] = {**fwd["sol"], "data": full_gain, "ncol": full_gain.shape[1]}
    fwd_mixed["_orig_sol"] = full_gain.copy()

    return SimpleNamespace(
        info=info,
        fwd=fwd_mixed,
        surf_fwd=fwd,
        cov=cov,
        subjects_dir=tmp_path,
        aseg_path=aseg_path,
        vol_mri=vol_mri,
    )


@pytest.fixture
def make_go_trials():
    """Factory for a synthetic 20-trial go table (10 Fast, 10 Slow, easy/ambiguous)."""

    def _make(dt_ms=None) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "condition": ["Fast"] * 10 + ["Slow"] * 10,
                "run": [1] * 20,
                "nTrialIndex": list(range(1, 11)) * 2,
                "trial_class_name": ["easy", "ambiguous"] * 10,
                "choice_side": [1.0] * 20,
                "primary_analysis_eligible": [True] * 20,
                "dt_ms": list(range(10)) + list(range(100, 110)) if dt_ms is None else dt_ms,
            }
        )

    return _make


@pytest.fixture
def write_band_power():
    """Write a synthetic band-power HDF5 file (and optionally its trials TSV) under a layout."""
    import h5py

    from meg_tokens.core.constants import PARCELLATION

    def _write(
        layout,
        lock: str,
        power: np.ndarray,
        times: np.ndarray,
        trials: pd.DataFrame | None = None,
        *,
        subject: str = "H01",
        stream: str = "dss",
        variant: str | None = None,
        bands: np.ndarray | None = None,
    ) -> Path:
        path = layout.band_power(
            subject=subject,
            stream=stream,
            lock=lock,
            space=PARCELLATION,
            variant=variant,
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as handle:
            handle["power"] = power
            handle["times"] = times
            handle["bands"] = np.arange(3) if bands is None else bands
            for key in ("band_edges_hz", "sources", "n_sources"):
                handle[key] = np.arange(3)
        if trials is not None:
            trials.to_csv(
                layout.band_power_trials(subject=subject, stream=stream, lock=lock),
                sep="\t",
                index=False,
            )
        return path

    return _write


def _shaped_noise(rng, n_sources, n_times, sfreq, exponent):
    """Gaussian noise whose power goes as frequency to ``exponent``, 1-150 Hz."""
    freqs = np.fft.rfftfreq(n_times, 1 / sfreq)
    gain = np.zeros_like(freqs)
    band = (freqs >= 1) & (freqs <= 150)
    gain[band] = freqs[band] ** (exponent / 2)
    noise = np.fft.irfft(
        np.fft.rfft(rng.standard_normal((n_sources, n_times)), axis=1) * gain,
        n=n_times,
        axis=1,
    )
    return noise / noise.std(axis=1, keepdims=True)


@pytest.fixture
def tonic_recording():
    """Sixty sensors of shaped noise, optionally with a rising-spectrum tonic muscle source."""
    import mne

    def _make(
        *, with_muscle: bool = True, exponent: float = -1.0, seed: int = 0
    ) -> mne.io.RawArray:
        rng = np.random.default_rng(seed)
        sfreq = 600.0
        n_times = 36000
        n_channels = 60
        times = np.arange(n_times) / sfreq
        waxing = 1 + 0.8 * np.sin(2 * np.pi * np.outer(rng.uniform(0.05, 0.5, n_channels), times))
        data = rng.standard_normal((n_channels, n_channels)) @ (
            _shaped_noise(rng, n_channels, n_times, sfreq, exponent) * waxing
        )
        if with_muscle:
            envelope = 1 + 0.8 * np.sin(2 * np.pi * 0.2 * times)
            muscle = _shaped_noise(rng, 1, n_times, sfreq, 1.0)[0] * envelope
            data[:6] += 20 * np.outer(rng.uniform(0.5, 1.0, 6), muscle)
        info = mne.create_info([f"M{i:02d}" for i in range(n_channels)], sfreq, "mag")
        return mne.io.RawArray(data * 1e-13, info, verbose=False)

    return _make


@pytest.fixture
def cohort_checks(tmp_path):
    """Two subjects' cleaning check files (H05, H06), no tonic muscle and five R peaks each."""
    h5py = pytest.importorskip("h5py")
    from meg_tokens.io import DerivativeLayout
    from meg_tokens.workflows.checks import LOCKED_KINDS

    project = ProjectConfig(data_root=tmp_path)
    layout = DerivativeLayout(project.bids_root, task=project.task)
    line_freqs = np.arange(50.0, 130.0, 0.1)
    freqs = np.arange(1.0, 150.0, 0.5)
    times = np.linspace(-0.5, 0.8, 27)
    for subject in ("H05", "H06"):
        path = layout.checks(subject=subject, check="cleaning")
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as handle:
            group = handle.create_group("Fast1")
            spec = np.ones((3, freqs.size))
            for name, values in {
                "line_freqs": line_freqs,
                "freqs": freqs,
                "locked_times": times,
                "rim": np.array([0]),
                **{f"line_{v}": np.ones((3, line_freqs.size)) for v in ("raw", "zapline", "notch")},
                **{f"spectrum_{v}": spec for v in ("raw", "trunk", "dss", "ica")},
                **{
                    f"locked/{k}/{v}": np.ones(times.size)
                    for k in LOCKED_KINDS
                    for v in ("trunk", "dss", "ica")
                },
            }.items():
                group[name] = values
            group.attrs.update(
                {
                    f"kept_{k}_{v}": 5 if k == "ecg" else 20
                    for k in LOCKED_KINDS
                    for v in ("trunk", "dss", "ica")
                }
            )
    return project, layout


@pytest.fixture(scope="session")
def synth_deep_mixed():
    """Shared synthetic mixed source space with 42 HCP-MMP1 labels and 17 volume labels."""
    from types import SimpleNamespace

    import mne
    from mne.io.constants import FIFF

    from meg_tokens.analysis.deep_sources_simulation import SubjectRun1Assets
    from meg_tokens.meg.band_power import averaging_matrix
    from meg_tokens.meg.sources import (
        DEPTH,
        LOOSE,
        VOLUME_LABELS,
        cleaned_forward,
        cleaned_noise,
        empirical_band_covariance,
        inverse_matrix,
    )

    idx = np.arange(24)
    th = np.arccos(1.0 - 0.85 * (idx + 0.5) / 24)
    ph = 2.0 * np.pi * idx / ((1.0 + np.sqrt(5.0)) / 2.0)
    pos = 0.11 * np.column_stack(
        [np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)]
    )
    info = mne.create_info([f"MAG{i:02d}" for i in range(24)], sfreq=200.0, ch_types="mag")
    with info._unlock():
        info["dev_head_t"] = mne.transforms.Transform("meg", "head", np.eye(4))
        for i, ch in enumerate(info["chs"]):
            ch["coil_type"] = FIFF.FIFFV_COIL_POINT_MAGNETOMETER
            ch["coord_frame"] = FIFF.FIFFV_COORD_DEVICE
            ez = pos[i] / 0.11
            ex = np.cross([0.0, 0.0, 1.0], ez)
            ex /= np.linalg.norm(ex)
            ch["loc"] = np.concatenate([pos[i], ex, np.cross(ez, ex), ez])
    ico = mne.surface._get_ico_surface(1)
    n_v = len(ico["rr"])
    tris = ico["tris"].astype(np.int32)
    base_h = {
        "type": "surf",
        "np": n_v,
        "ntri": len(tris),
        "coord_frame": FIFF.FIFFV_COORD_MRI,
        "nn": ico["nn"].astype(np.float64),
        "tris": tris,
        "nuse": n_v,
        "nuse_tri": len(tris),
        "inuse": np.ones(n_v, dtype=np.int32),
        "vertno": np.arange(n_v, dtype=np.int32),
        "use_tris": tris.copy(),
        "subject_his_id": "synth",
        **dict.fromkeys(("nearest", "nearest_dist", "pinfo", "patch_inds", "dist", "dist_limit")),
    }
    h_ids = ((-0.04, FIFF.FIFFV_MNE_SURF_LEFT_HEMI), (0.04, FIFF.FIFFV_MNE_SURF_RIGHT_HEMI))
    hemis = [
        {**base_h, "id": h, "rr": ico["rr"].astype(np.float64) * 0.035 + [x, 0.0, 0.02]}
        for x, h in h_ids
    ]
    vol = mne.setup_volume_source_space(
        None,
        pos=20.0,
        sphere=(0.0, 0.0, 0.0, 0.045),
        add_interpolator=False,
        verbose=False,
    )
    vol[0].update(type="vol", subject_his_id="synth", coord_frame=FIFF.FIFFV_COORD_MRI)
    src = mne.SourceSpaces([*hemis, vol[0]])
    sphere = mne.make_sphere_model((0.0, 0.0, -0.005), head_radius=0.095, verbose=False)
    trans = mne.transforms.Transform("head", "mri", np.eye(4))
    fwd = mne.make_forward_solution(info, trans, src, sphere, meg=True, eeg=False, verbose=False)
    rng = np.random.default_rng(19)
    pats = np.random.default_rng(7).standard_normal((24, 4))
    filts = np.linalg.pinv(pats) + 0.3 * np.random.default_rng(8).standard_normal((4, 24))
    clean_op = np.eye(24) - pats @ np.linalg.solve(filts @ pats, filts)
    fwd_c = cleaned_forward(info, fwd, clean_op)
    basis = rng.standard_normal((24, 24))
    cov_b = mne.Covariance(
        1e-26 * (np.eye(24) + 0.05 * (basis @ basis.T) / 24),
        list(info.ch_names),
        [],
        [],
        1000,
    )
    inv = mne.minimum_norm.make_inverse_operator(
        info,
        fwd_c,
        cleaned_noise(info, cov_b, clean_op),
        loose=LOOSE,
        depth=DEPTH,
        rank={"mag": 20},
        verbose=False,
    )
    inv_names, k_inv, n_ctx, n_vol = inverse_matrix(info, inv)
    codes = (
        "AVI",
        "AAIC",
        "MI",
        "FOP4",
        "FOP5",
        "FOP2",
        "FOP3",
        "FOP1",
        "43",
        "OP4",
        "44",
        "45",
        "47l",
        "8BM",
        "SCEF",
        "24dv",
        "p24pr",
        "6ma",
        "24dd",
        "a24pr",
        "p32pr",
    )
    labels = [
        mne.Label(v, hemi=h, name=f"{'L' if h == 'lh' else 'R'}_{c}_ROI-{h}", subject="synth")
        for h in ("lh", "rh")
        for c, v in zip(codes, np.array_split(np.arange(n_v, dtype=int), len(codes)))
    ]
    structs = dict(zip(VOLUME_LABELS, np.array_split(np.arange(n_vol), len(VOLUME_LABELS))))
    avg_mat, _ = averaging_matrix(fwd["src"], labels, structs)
    er = clean_op @ (1e-13 * rng.standard_normal((24, 12800)))
    er_cov, _ = empirical_band_covariance(
        mne.io.RawArray(er, info.copy(), verbose=False),
        "beta",
        n_jobs=1,
    )
    er_band_power = float(np.trace(er_cov.data))
    er_rfft = np.fft.rfft(er, axis=1)
    fwd_ctx_mag = fwd_c.copy()
    fwd_ctx_mag["src"] = mne.SourceSpaces([fwd_c["src"][0].copy(), fwd_c["src"][1].copy()])
    fwd_ctx_mag["nsource"] = n_ctx
    fwd_ctx_mag["source_rr"] = fwd_c["source_rr"][:n_ctx].copy()
    fwd_ctx_mag["source_nn"] = fwd_c["source_nn"][: 3 * n_ctx].copy()
    fwd_ctx_mag["sol"] = {
        **fwd_c["sol"],
        "data": fwd_c["sol"]["data"][:, : 3 * n_ctx].copy(),
        "ncol": 3 * n_ctx,
    }
    fwd_ctx_mag["_orig_sol"] = fwd_c["_orig_sol"][:, : 3 * n_ctx].copy()
    assets = SubjectRun1Assets(
        layout=None,
        subjects_dir=Path("."),
        operator=clean_op,
        rank=20,
        fwd_path=Path("fwd.fif"),
        inv_path=Path("inv.fif"),
        fwd=fwd,
        inv=inv,
        fwd_clean=fwd_c,
        fwd_mag=fwd_c,
        fwd_ctx_mag=fwd_ctx_mag,
        inv_names=inv_names,
        mag_names=list(info.ch_names),
        k_inv=k_inv,
        n_cortex=n_ctx,
        n_vol=n_vol,
        raw_info=info,
        sim_info=info,
        anatomy="synth",
        labels=labels,
        structures=structs,
        avg_mat=avg_mat,
        er_clean=er,
        er_band_power=er_band_power,
        band_noise_cov=cov_b,
        snr_rec=1.8,
    )
    return SimpleNamespace(
        **vars(assets),
        er_rfft=er_rfft,
        info=info,
        trans=trans,
        src=src,
        sphere=sphere,
        M=clean_op,
        cov_broad=cov_b,
        sfreq=200.0,
        assets=assets,
    )
