import pandas as pd

from meg_tokens.behavior.schema import CLASSIFICATION_COLUMNS, RAW_TRIAL_COLUMNS
from meg_tokens.behavior.tdms_bids import read_raw_behavior_sidecar, write_beh_bids


class _FakeGroup:
    def __init__(self, name, properties):
        self.name = name
        self.properties = properties


class _FakeTdmsFile:
    def __init__(self, groups):
        self._groups = groups

    def groups(self):
        return self._groups


def test_write_beh_bids_uses_bids_entities_and_omits_classification(tmp_path, monkeypatch, events_str):
    fake = _FakeTdmsFile([_FakeGroup("TrialData0", {"Events": events_str})])
    monkeypatch.setattr("meg_tokens.behavior.tdms.TdmsFile", lambda path: fake)

    tdms_path = tmp_path / "H02Slow1_180213.tdms"
    tdms_path.write_text("")
    bids_root = tmp_path / "BIDS"

    written = write_beh_bids(tdms_path, bids_root=bids_root)

    assert written == (
        bids_root / "sub-H02" / "beh" / "sub-H02_task-tokens_acq-slow_run-1_beh.tsv"
    )
    df = pd.read_csv(written, sep="\t")
    assert len(df) == 1
    assert list(df.columns) == RAW_TRIAL_COLUMNS
    assert set(CLASSIFICATION_COLUMNS).isdisjoint(df.columns)
    assert {"tEnterCenter", "nTokenNum", "nProb"}.isdisjoint(df.columns)
    assert df.loc[0, "sTrialClassRaw"] == "x"
    assert df.loc[0, "sp_design_correct"]
    assert written.with_suffix(".json").exists()


def test_read_raw_behavior_sidecar_recovers_run_identity(tmp_path, monkeypatch, events_str):
    fake = _FakeTdmsFile([_FakeGroup("TrialData0", {"Events": events_str})])
    monkeypatch.setattr("meg_tokens.behavior.tdms.TdmsFile", lambda path: fake)
    tdms_path = tmp_path / "H02Slow1_180213.tdms"
    tdms_path.write_text("")

    written = write_beh_bids(tdms_path, bids_root=tmp_path / "BIDS")
    metadata = read_raw_behavior_sidecar(written)

    assert metadata["subject"] == "H02"
    assert metadata["condition"] == "Slow"
    assert metadata["run"] == 1
    assert metadata["acquisition_date"] == "180213"
    assert metadata["source_file"] == str(tdms_path)
