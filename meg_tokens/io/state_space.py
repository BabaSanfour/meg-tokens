"""Readers and writers for state-space HDF5 and tabular derivatives."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from coco_pipe.io import DataContainer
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

_GEOMETRY_ATTRS = ("smooth_sigmas_ms", "turn_window_s", "turn_wide_window_s", "turn_margin_s")
_PCA_SPLITS = ("class12", "quintile", "err_ch")


def read_hdf5_strings(dataset: Any) -> list[str]:
    """Decode a 1D HDF5 string dataset to a Python list of strings."""
    return [str(item) for item in dataset.asstr()[:].tolist()]


def _h5_tree(node: h5py.Group | h5py.Dataset) -> Any:
    if isinstance(node, h5py.Group):
        return {key: _h5_tree(val) for key, val in node.items()}
    return node[:]


def write_h5(
    path: Path, datasets: Mapping[str, Any], attrs: Mapping[str, Any] | None = None
) -> Path:
    """Write flat or one-level grouped HDF5 datasets and root attributes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        for key, val in datasets.items():
            if isinstance(val, Mapping):
                grp = handle.create_group(key)
                for sub_key, sub_val in val.items():
                    grp.create_dataset(sub_key, data=sub_val)
            else:
                handle.create_dataset(key, data=val)
        if attrs:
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
            "sources": read_hdf5_strings(handle["sources"]),
            "bands": read_hdf5_strings(handle["bands"]),
            "times": handle["times"][:],
        }


def load_band_container(
    power_ds: h5py.Dataset,
    band_idx: int,
    cortex_mask: np.ndarray,
    trials: pd.DataFrame,
    *,
    measure: str | None = None,
    baseline_ref: np.ndarray | None = None,
    time_mask: np.ndarray | None = None,
) -> tuple[DataContainer, np.ndarray | None]:
    """Read one cortical band into a ``DataContainer`` and normalize."""
    raw = power_ds[:, band_idx, cortex_mask, :]
    if time_mask is not None:
        raw = raw[..., time_mask]
    if measure == "db_run":
        base = np.asarray(baseline_ref, dtype=np.float64)[:, :, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            arr = 10.0 * np.log10(raw / base)
    elif measure == "log10":
        with np.errstate(divide="ignore", invalid="ignore"):
            arr = np.log10(raw, dtype=np.float64)
    else:
        arr = np.asarray(raw, dtype=np.float64)
    del raw
    arr[~np.isfinite(arr)] = np.nan
    ids = trials["trial_id"].astype(str).to_numpy(dtype=object)
    dc = DataContainer(arr, dims=("obs", "space", "time"), ids=ids)
    if measure != "log10":
        return dc, None
    if baseline_ref is not None:
        dc.data -= np.asarray(baseline_ref, dtype=np.float64)[None, :, None]
        return dc, None
    center = dc.data.mean(dim=("obs", "time"))
    dc.data -= center
    return dc, center.to_numpy()


def read_trial_table(steps: StateSpaceLayout, subject: str, lock: str) -> pd.DataFrame:
    """Read one participant's joined Step 1 trial table for ``lock``."""
    path = require_file(
        steps.trial_table(subject=subject, lock=lock),
        purpose=f"{subject} {lock} trial table",
    )
    return load_table(path, converters={"token_directions": str})


def read_trial_latents(
    steps: StateSpaceLayout, subject: str, lock: str = "decision"
) -> dict[str, np.ndarray]:
    """Read Step 1 single-trial model latents HDF5 for one subject and lock."""
    path = require_file(
        steps.trial_latents(subject=subject, lock=lock),
        purpose=f"{subject} {lock} trial latents",
    )
    with h5py.File(path, "r") as handle:
        return {key: handle[key][:] for key in handle if key != "trial_id"}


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
            beh_layout.behavior(subject, run=f"{run:02d}", condition=const.CONDITION_KEYS[cond]),
            converters=converters,
        )
        validate_behavior_table(table)
        out[(cond, run)] = table
    return out


def _read_lock_projection(grp: h5py.Group, fit_names: list[str]) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "times": grp["times"][:],
        "fit_scores": grp["fit_scores"][:],
        "fit_names": fit_names,
    }
    for key in ("fit_counts", "quintile_dt_ms", "projected_variance_ratio"):
        if key in grp:
            entry[key] = grp[key][:]
    for pfx in _PCA_SPLITS:
        if f"{pfx}_scores" not in grp:
            continue
        entry[f"{pfx}_scores"] = grp[f"{pfx}_scores"][:]
        if f"{pfx}_counts" in grp:
            entry[f"{pfx}_counts"] = grp[f"{pfx}_counts"][:]
        if f"{pfx}_names" in grp:
            entry[f"{pfx}_names"] = read_hdf5_strings(grp[f"{pfx}_names"])
    return entry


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
        fit_names = read_hdf5_strings(handle["fit_groups"]) if "fit_groups" in handle else []
        out: dict[str, Any] = {"fit_groups": fit_names, "projections": {}}
        if "subjects" in handle:
            out["subjects"] = read_hdf5_strings(handle["subjects"])
        if load_basis:
            out["components"] = handle["components"][:]
            out["mean"] = handle["mean"][:]
            out["sources"] = read_hdf5_strings(handle["sources"])
            out["explained_variance_ratio"] = handle["explained_variance_ratio"][:]
        for lock in locks:
            if f"projections/{lock}" not in handle:
                raise KeyError(f"{path}: no projections for lock {lock!r}")
            out["projections"][lock] = _read_lock_projection(
                handle[f"projections/{lock}"], fit_names
            )
    return out


def read_step2_cell_bundle(
    steps: StateSpaceLayout, bands: Sequence[str], locks: Sequence[str]
) -> dict[str, Any]:
    """Load Step 2 ``pca/summary.tsv`` and per-band PCA bases and lock projections."""
    summary_df = load_table(require_file(steps.pca_summary(), purpose="Step 2 pca/summary.tsv"))
    summary_df = summary_df.loc[summary_df["band"].isin(bands)].reset_index(drop=True)
    projections: dict[str, dict[str, dict[str, Any]]] = {}
    bundle: dict[str, Any] = {
        "summary": summary_df,
        "components": {},
        "mean": {},
        "sources": {},
        "subjects": [],
        "projections": projections,
        "variance": {},
    }
    for band in bands:
        data = read_pca_band(steps, band, locks=locks, load_basis=True)
        bundle["components"][band] = data["components"]
        bundle["mean"][band] = data["mean"]
        bundle["sources"][band] = data["sources"]
        band_subjects = data["subjects"]
        if bundle["subjects"] and band_subjects != bundle["subjects"]:
            raise ValueError(f"{steps.pca_band(band=band)}: subjects differ from the other bands")
        bundle["subjects"] = band_subjects
        pvr_by_lock: dict[str, np.ndarray] = {}
        for lock in locks:
            entry = data["projections"][lock]
            pvr_by_lock[lock] = entry["projected_variance_ratio"]
            projections.setdefault(lock, {})[band] = entry
        band_sum = summary_df.loc[summary_df["band"] == band].sort_values("component")
        bundle["variance"][band] = {
            "fit_evr": data["explained_variance_ratio"],
            "replicated_mask": band_sum["named"].to_numpy(dtype=bool),
            "projected_variance_ratio": pvr_by_lock,
        }
    return bundle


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
            "bands": read_hdf5_strings(handle["bands"]),
            "trial_ids": read_hdf5_strings(handle["trial_id"]),
        }


def load_subject_lock(
    steps: StateSpaceLayout,
    subject: str,
    lock: str,
    *,
    top_k: int | None = None,
    with_scores: bool = True,
) -> dict[str, Any]:
    """Read one participant's Step 1 trial table and optional Step 2 single-trial scores."""
    out: dict[str, Any] = {"subject": subject, "trials": read_trial_table(steps, subject, lock)}
    if with_scores:
        out.update(read_single_trial_scores(steps, subject, lock, top_k=top_k))
    return out


def read_run_baselines(steps: StateSpaceLayout) -> dict[str, Any]:
    """Read Step 2 ``run_baselines.h5`` with string datasets decoded."""
    path = require_file(steps.pca_run_baselines(), purpose="Step 2 run baselines")
    with h5py.File(path, "r") as handle:
        return {
            key: (
                read_hdf5_strings(handle[key])
                if handle[key].dtype.kind in ("S", "O", "U")
                else handle[key][:]
            )
            for key in handle
        }


def read_geometry_band(steps: StateSpaceLayout, band: str) -> dict[str, Any]:
    """Read Step 3 ``band-{band}_geometry.h5`` metrics and attributes."""
    path = require_file(steps.geometry_band(band=band), purpose=f"Step 3 {band} geometry.h5")
    with h5py.File(path, "r") as handle:
        return {
            **{key: read_hdf5_strings(handle[key]) for key in ("subjects", "groups")},
            **{
                key: _h5_tree(handle[key])
                for key in ("times", "speed_times", "condition_metrics", "pair_metrics")
            },
            **{key: handle.attrs[key] for key in _GEOMETRY_ATTRS if key in handle.attrs},
        }


def read_class_paths_3d(path: Path) -> dict[str, dict[str, Any]]:
    """Read ``class_paths_3d.h5`` grouped by band."""
    with h5py.File(require_file(path, purpose="3D class paths"), "r") as handle:
        return {
            band: {
                "times": grp["times"][:],
                "paths": grp["paths"][:],
                "class_names": read_hdf5_strings(grp["class_names"]),
                "t_first_token_s": grp["t_first_token_s"][:],
                "t_press_s": grp["t_press_s"][:],
                "first_token_clipped": grp["first_token_clipped"][:],
            }
            for band, grp in handle.items()
        }


def read_toward_chosen_error_curves(path: Path) -> dict[tuple[str, int], dict[str, np.ndarray]]:
    """Read ``toward_chosen_error_curves.h5`` keyed by ``(band, component)``."""
    out: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    with h5py.File(require_file(path, purpose="toward-chosen error curves"), "r") as handle:
        for band, band_grp in handle.items():
            for pc_key, pc_grp in band_grp.items():
                comp = int(pc_key.removeprefix("pc"))
                out[(str(band), comp)] = {key: pc_grp[key][:] for key in pc_grp}
    return out


def read_sentinel_signals(
    path: str | Path, lock: str, trial_ids: Sequence[str]
) -> dict[str, np.ndarray]:
    """Load the four sentinel traces for ``lock`` verifying exact ``trial_id`` alignment."""
    expected = [str(tid) for tid in trial_ids]
    h5_path = require_file(path, purpose=f"{lock} sentinel signals")
    with h5py.File(h5_path, "r") as handle:
        grp = handle[lock]
        stored = read_hdf5_strings(grp["trial_id"])
        if stored != expected:
            raise ValueError(
                f"{h5_path} ({lock}): trial_id mismatch ({len(stored)} vs {len(expected)})"
            )
        return {name: grp[name][:] for name in const.SENTINEL_NAMES}


__all__ = [
    "band_power_path",
    "load_band_container",
    "load_subject_lock",
    "read_band_power_meta",
    "read_class_paths_3d",
    "read_geometry_band",
    "read_hdf5_strings",
    "read_pca_band",
    "read_pca_replication",
    "read_run_baselines",
    "read_sentinel_signals",
    "read_single_trial_scores",
    "read_ssm_fits",
    "read_stage1_behavior",
    "read_step2_cell_bundle",
    "read_toward_chosen_error_curves",
    "read_trial_latents",
    "read_trial_table",
    "write_analysis_dataset_description",
    "write_h5",
]
