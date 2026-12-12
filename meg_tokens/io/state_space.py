"""Readers and writers for state-space HDF5 and tabular derivatives."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import h5py
from mne_bids import make_dataset_description
import numpy as np
import pandas as pd

from meg_tokens import __version__
from meg_tokens.behavior.schema import behavior_table_converters, validate_behavior_table
from meg_tokens.core import constants as const
from meg_tokens.io.contract import load_table, require_file
from meg_tokens.io.layout import DerivativeLayout, StateSpaceLayout

if TYPE_CHECKING:
    from meg_tokens.core import StateSpaceConfig


def _read_strings(dataset: h5py.Dataset) -> list[str]:
    return [str(item) for item in dataset.asstr()[:].tolist()]


def _read_h5_tree(node: h5py.Group | h5py.Dataset) -> Any:
    """Groups as mappings, string datasets as lists of ``str``, other datasets as arrays."""
    if isinstance(node, h5py.Group):
        return {key: _read_h5_tree(val) for key, val in node.items()}
    return _read_strings(node) if node.dtype.kind in ("S", "O", "U") else node[()]


def _write_h5_tree(node: h5py.Group, datasets: Mapping[str, Any]) -> None:
    for key, val in datasets.items():
        if isinstance(val, Mapping):
            _write_h5_tree(node.create_group(key), val)
        else:
            node.create_dataset(key, data=val)


def write_h5(
    path: Path,
    datasets: Mapping[str, Any],
    attrs: Mapping[str, Any] | None = None,
    *,
    mode: str = "w",
) -> Path:
    """Write nested mappings as HDF5 groups and arrays as datasets, with root attributes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, mode) as handle:
        _write_h5_tree(handle, datasets)
        handle.attrs.update(attrs or {})
    return path


def write_single_trial_scores(
    path: Path, scores: np.ndarray, datasets: Mapping[str, Any], attrs: Mapping[str, Any]
) -> Path:
    """Write bands x trials x times x components scores, chunked for reading trial blocks."""
    _, n_trials, n_times, n_components = scores.shape
    chunks = (1, min(n_trials, const.STATE_SPACE_TRIAL_BLOCK), n_times, n_components)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        handle.create_dataset("scores", data=scores, chunks=chunks)
        _write_h5_tree(handle, datasets)
        handle.attrs.update(attrs)
    return path


def write_analysis_dataset_description(analysis_root: Path) -> Path:
    """Create BIDS ``dataset_description.json`` in ``analysis_root``."""
    analysis_root.mkdir(parents=True, exist_ok=True)
    make_dataset_description(
        path=analysis_root,
        name="MEG Tokens state-space analysis derivatives",
        dataset_type="derivative",
        overwrite=True,
        generated_by=[
            {
                "Name": "meg-tokens",
                "Version": __version__,
                "Description": "State-space and cortical time-frequency analyses.",
            }
        ],
    )
    return analysis_root / "dataset_description.json"


def band_power_path(
    meg_layout: DerivativeLayout,
    config: StateSpaceConfig,
    subject: str,
    lock: str,
) -> Path:
    """Return and verify the Stage 2 band-power HDF5 path for one subject and lock."""
    path = meg_layout.band_power(
        subject=subject,
        stream=config.stream,
        lock=lock,
        space=const.PARCELLATION,
        variant=config.source_variant,
    )
    return require_file(path, purpose=f"{subject} {config.stream} {lock} band power")


def read_band_power_meta(path: Path) -> dict[str, Any]:
    """Read ``sources``, ``bands``, and ``times`` from a Stage 2 band-power HDF5."""
    with h5py.File(require_file(path, purpose="Stage 2 band power"), "r") as handle:
        return {
            "sources": _read_strings(handle["sources"]),
            "bands": _read_strings(handle["bands"]),
            "times": handle["times"][:],
        }


def read_band_power(
    path: Path, band_idx: int, source_mask: np.ndarray, time_mask: np.ndarray | None = None
) -> np.ndarray:
    """Read one band's linear power (trials x selected sources x selected times)."""
    with h5py.File(path, "r") as handle:
        power = handle["power"][:, band_idx, source_mask, :]
    return power if time_mask is None else power[..., time_mask]


def read_trial_table(steps: StateSpaceLayout, subject: str, lock: str) -> pd.DataFrame:
    """Read one participant's joined Step 1 trial table for ``lock``."""
    path = require_file(
        steps.trial_table(subject=subject, lock=lock),
        purpose=f"{subject} {lock} trial table",
    )
    return load_table(path, converters={"token_directions": str})


def read_ssm_fits(beh_layout: DerivativeLayout, subject: str) -> pd.DataFrame:
    """One participant's Fast and Slow sequential-sampling model fits."""
    return pd.concat(
        [
            load_table(
                require_file(
                    beh_layout.behavior_subject_analysis(subject, f"ssmcomparison{speed}"),
                    purpose=f"{subject} {speed} SSM comparison fits",
                )
            )
            for speed in const.TASK_CONDITION_KEYS
        ],
        ignore_index=True,
    )


def read_ssm_expanded_bounds(beh_layout: DerivativeLayout, subject: str) -> pd.DataFrame:
    """One participant's expanded-bounds sequential-sampling model robustness fits."""
    path = require_file(
        beh_layout.behavior_subject_analysis(subject, "ssmrobustnessexpandedbounds"),
        purpose=f"{subject} SSM expanded-bounds robustness fits",
    )
    return load_table(path)


def read_trial_features(beh_layout: DerivativeLayout) -> pd.DataFrame:
    """Read the group canonical behavioural trial-features table."""
    path = require_file(
        beh_layout.behavior_trial_features(),
        purpose="group behavioural trial features",
    )
    return load_table(path, converters={"token_directions": str})


def read_individual_profile(beh_layout: DerivativeLayout) -> pd.DataFrame:
    """Read the group participant behavioural profile table."""
    path = require_file(
        beh_layout.behavior_analysis("individualprofile"),
        purpose="group participant behavioural profile",
    )
    return load_table(path)


def read_stage1_behavior(
    beh_layout: DerivativeLayout,
    subject: str,
    trial_tables: Sequence[pd.DataFrame],
    conditions: Sequence[str],
) -> dict[tuple[str, int], pd.DataFrame]:
    """Load Stage 1 behavior run tables for ``(condition, run)`` pairs present in ``trial_tables``."""
    pairs = {
        (str(cond), int(run))
        for table in trial_tables
        for cond, run in zip(table["condition"], table["run"], strict=True)
        if str(cond) in conditions and pd.notna(run)
    }
    converters = behavior_table_converters()
    out: dict[tuple[str, int], pd.DataFrame] = {}
    for cond, run in sorted(pairs):
        table = load_table(
            beh_layout.behavior(
                subject=subject, run=f"{run:02d}", condition=const.CONDITION_KEYS[cond]
            ),
            converters=converters,
        )
        validate_behavior_table(table)
        out[(cond, run)] = table
    return out


def read_pca_band(
    steps: StateSpaceLayout,
    band: str,
    *,
    locks: Sequence[str] = (),
    load_basis: bool = True,
) -> dict[str, Any]:
    """Read Step 2 ``band-{band}_pca.h5`` basis datasets and requested lock projections."""
    path = require_file(steps.pca_band(band=band), purpose=f"Step 2 {band} pca.h5")
    with h5py.File(path, "r") as handle:
        fit_names = _read_strings(handle["fit_groups"]) if "fit_groups" in handle else []
        out: dict[str, Any] = {"fit_groups": fit_names, "projections": {}}
        if "subjects" in handle:
            out["subjects"] = _read_strings(handle["subjects"])
        if load_basis:
            out["components"] = handle["components"][:]
            out["mean"] = handle["mean"][:]
            out["sources"] = _read_strings(handle["sources"])
            out["explained_variance_ratio"] = handle["explained_variance_ratio"][:]
        for lock in locks:
            if f"projections/{lock}" not in handle:
                raise KeyError(f"{path}: no projections for lock {lock!r}")
            projection = _read_h5_tree(handle[f"projections/{lock}"])
            out["projections"][lock] = {**projection, "fit_names": fit_names}
    return out


def read_pca_replication(steps: StateSpaceLayout, band: str) -> np.ndarray:
    """Read Step 2 split-half replication ``abs_cosines`` for ``band``."""
    path = require_file(steps.pca_replication(band=band), purpose=f"Step 2 {band} replication")
    with h5py.File(path, "r") as handle:
        return handle["split_half/abs_cosines"][:]


def read_single_trial_scores(
    steps: StateSpaceLayout, subject: str, lock: str, *, top_k: int | None = None
) -> dict[str, Any]:
    """Read Step 2 single-trial PCA scores for one participant and lock."""
    path = require_file(
        steps.pca_single_trials(subject=subject, lock=lock),
        purpose=f"{subject} {lock} single-trial PCA scores",
    )
    with h5py.File(path, "r") as handle:
        scores = handle["scores"][..., :top_k] if top_k is not None else handle["scores"][:]
        return {
            "times": handle["times"][:],
            "scores": scores,
            "bands": _read_strings(handle["bands"]),
            "trial_ids": _read_strings(handle["trial_id"]),
        }


def read_run_baselines(steps: StateSpaceLayout) -> dict[str, Any]:
    """Read Step 2 ``run_baselines.h5``."""
    path = require_file(steps.pca_run_baselines(), purpose="Step 2 run baselines")
    with h5py.File(path, "r") as handle:
        return _read_h5_tree(handle)


def read_subject_run_baselines(
    steps: StateSpaceLayout, subject: str
) -> tuple[list[str], dict[tuple[str, str], np.ndarray]]:
    """One participant's baseline power (bands x sources) by ``(condition, run)``, and the bands."""
    stored = read_run_baselines(steps)
    keys = zip(stored["subject"], stored["condition"], stored["run"], strict=True)
    by_run = {
        (condition, run): stored["b_run_linear"][row]
        for row, (name, condition, run) in enumerate(keys)
        if name == subject
    }
    return stored["bands"], by_run


def read_geometry_band(steps: StateSpaceLayout, band: str) -> dict[str, Any]:
    """Read Step 3 ``band-{band}_geometry.h5`` metrics and attributes."""
    path = require_file(steps.geometry_band(band=band), purpose=f"Step 3 {band} geometry.h5")
    with h5py.File(path, "r") as handle:
        return {**_read_h5_tree(handle), **handle.attrs}


def read_class_paths_3d(path: Path) -> dict[str, dict[str, Any]]:
    """Read ``class_paths_3d.h5`` by band."""
    with h5py.File(require_file(path, purpose="3D class paths"), "r") as handle:
        return _read_h5_tree(handle)


def read_toward_chosen_error_curves(path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    """Read ``toward_chosen_error_curves.h5`` by ``(band, component)``."""
    with h5py.File(require_file(path, purpose="toward-chosen error curves"), "r") as handle:
        by_band = _read_h5_tree(handle)
    return {
        (band, int(name.removeprefix("pc"))): curves
        for band, components in by_band.items()
        for name, curves in components.items()
    }


def read_sentinel_signals(
    path: str | Path, lock: str, trial_ids: Sequence[str]
) -> dict[str, np.ndarray]:
    """Load the four sentinel traces for ``lock`` verifying exact ``trial_id`` alignment."""
    expected = [str(tid) for tid in trial_ids]
    h5_path = require_file(path, purpose=f"{lock} sentinel signals")
    with h5py.File(h5_path, "r") as handle:
        grp = handle[lock]
        stored = _read_strings(grp["trial_id"])
        if stored != expected:
            raise ValueError(
                f"{h5_path} ({lock}): trial_id mismatch ({len(stored)} vs {len(expected)})"
            )
        return {name: grp[name][:] for name in const.SENTINEL_NAMES}


def read_timing_reliability_mask(
    path: Path,
    key_cols: Sequence[str],
    *,
    lock: str = const.COMMITMENT_TIMING_PRIMARY_LOCK,
) -> dict[tuple[Any, ...], bool]:
    """Read per-target reliability flags for ``lock`` from a shift-0 lag-regression table."""
    df = load_table(require_file(path, purpose=f"shift-0 {lock} lag regression"))
    sub = df.loc[df["lock"].eq(lock)].drop_duplicates(list(key_cols))
    return {
        tuple(row[:-1]): bool(row[-1])
        for row in sub[[*key_cols, "reliable"]].itertuples(index=False, name=None)
    }


def read_participant_kernel_drop(path: Path) -> pd.DataFrame:
    """Read participant-level 0-0.5 s token-sensitivity kernel drops."""
    return load_table(require_file(path, purpose="participant token-kernel drops"))


__all__ = [
    "band_power_path",
    "read_band_power",
    "read_band_power_meta",
    "read_class_paths_3d",
    "read_geometry_band",
    "read_individual_profile",
    "read_participant_kernel_drop",
    "read_pca_band",
    "read_pca_replication",
    "read_run_baselines",
    "read_sentinel_signals",
    "read_single_trial_scores",
    "read_ssm_expanded_bounds",
    "read_ssm_fits",
    "read_stage1_behavior",
    "read_subject_run_baselines",
    "read_timing_reliability_mask",
    "read_toward_chosen_error_curves",
    "read_trial_features",
    "read_trial_table",
    "write_analysis_dataset_description",
    "write_h5",
    "write_single_trial_scores",
]
