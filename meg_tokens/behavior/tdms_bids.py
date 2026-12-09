"""Raw BIDS behavioral layer: TDMS logs transcribed under ``BIDS/sub-*/beh/``."""

from __future__ import annotations

import json
from pathlib import Path

from mne_bids import BIDSPath

from meg_tokens.behavior.tdms import parse_tdms_file, parse_tdms_filename
from meg_tokens.core.entities import condition_key, normalize_subject_id
from meg_tokens.io import save_table, sidecar_path


def write_beh_bids(tdms_path: str | Path, *, bids_root: str | Path, task: str = "tokens") -> Path:
    """Write one TDMS run as a raw-BIDS ``*_beh.tsv`` table plus JSON sidecar."""
    tdms_path = Path(tdms_path)
    run_info = parse_tdms_filename(tdms_path.name)
    table = parse_tdms_file(str(tdms_path))

    bids_path = BIDSPath(
        subject=run_info.subject,
        task=task,
        acquisition=condition_key(run_info.condition),
        run=run_info.run,
        datatype="beh",
        suffix="beh",
        extension=".tsv",
        root=Path(bids_root),
    )
    save_table(
        bids_path.fpath,
        table,
        metadata={
            "stage": "raw_bids",
            "subject": run_info.subject,
            "condition": run_info.condition,
            "run": int(run_info.run),
            "acquisition_date": run_info.date,
            "source_file": str(tdms_path),
        },
    )
    return bids_path.fpath


def raw_behavior_files(bids_root: str | Path, subject: str, *, task: str = "tokens") -> list[Path]:
    """Return sorted staged raw behavioral TSV paths for one subject."""
    subject = normalize_subject_id(subject)
    beh_dir = Path(bids_root) / f"sub-{subject}" / "beh"
    return sorted(beh_dir.glob(f"sub-{subject}_task-{task}_*_beh.tsv"))


def read_raw_behavior_sidecar(table_path: str | Path) -> dict:
    """Read the metadata block recorded beside a staged raw behavioral TSV."""
    path = sidecar_path(Path(table_path))
    if not path.is_file():
        raise FileNotFoundError(f"No sidecar beside staged behavior table: {path}")
    with path.open() as stream:
        return json.load(stream).get("metadata", {})
