"""Parse raw Tokens-task TDMS files into canonical raw behavioral tables.

Extracts recorded trial fields and the designed success-probability profile
from LabVIEW ``Events`` blocks, then validates against ``RAW_TRIAL_COLUMNS``.
Trial classes are assigned downstream by :mod:`meg_tokens.behavior.classification`.
"""

import re
from dataclasses import dataclass

import pandas as pd
from nptdms import TdmsFile

from meg_tokens.behavior.math.probability import success_probability_profile
from meg_tokens.behavior.schema import (
    RAW_TRIAL_COLUMNS,
    parse_token_directions,
    validate_behavior_table,
)
from meg_tokens.core import normalize_subject_id


FILENAME_RE = re.compile(
    r"^(?P<subject>H(?:0[1-9]|[1-9][0-9]*))"
    r"(?P<condition>Slow|Fast|RT)(?P<run>[0-9]+)_(?P<date>[0-9]{6})\.tdms$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class TdmsRunInfo:
    """Canonical entities parsed from a behavioral TDMS filename."""

    subject: str
    condition: str
    run: str
    date: str


def parse_tdms_filename(filename: str) -> TdmsRunInfo:
    """Parse ``H<subject><condition><run>_<YYMMDD>.tdms`` into canonical entities."""
    match = FILENAME_RE.match(filename)
    if match is None:
        raise ValueError(f"Non-standard TDMS filename: {filename}")
    raw_condition = match.group("condition")
    # "RT".capitalize() would produce "Rt".
    return TdmsRunInfo(
        subject=normalize_subject_id(match.group("subject")),
        condition="RT" if raw_condition.upper() == "RT" else raw_condition.capitalize(),
        run=match.group("run"),
        date=match.group("date"),
    )


def parse_single_trial(events_str: str) -> dict:
    """Parse one TDMS trial group's ``Events`` property into ``RAW_TRIAL_COLUMNS``.

    Extracts scalar trial metadata, the designed ``sp_design_correct`` profile,
    and parallel ``nTokenDir`` / ``tTime`` lists from ``Tokens.Data`` (timestamps
    in ms; response-dependent scalar timestamps default to 0 when absent).
    """
    lines = [line.strip() for line in events_str.replace('\r\n', '\n').split('\n') if line.strip()]

    meta = {}
    n_token_dir_list = []
    t_time_list = []

    token_dir_re = re.compile(r'nTokenDir:\s*(\d+)')
    time_re = re.compile(r'tTime:\s*(\d+)')

    in_tokens = False
    for line in lines:
        if line.startswith("Tokens.Data:"):
            in_tokens = True
            continue
        if in_tokens:
            if line == ")":
                in_tokens = False
                continue
            token_dir_match = token_dir_re.search(line)
            time_match = time_re.search(line)
            if token_dir_match:
                n_token_dir_list.append(int(token_dir_match.group(1)))
            if time_match:
                t_time_list.append(int(time_match.group(1)))
        else:
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip().strip("'").strip('"')

    required_fields = (
        'nTrialIndex', 'nInitialTime', 'nCorrectChoice', 'tGO', 'tTrialEnd',
        'sTokenDirs', 'nOutcome',
    )
    missing_fields = [key for key in required_fields if key not in meta]
    if missing_fields:
        trial_hint = meta.get('nTrialIndex', '?')
        raise ValueError(
            f"Trial {trial_hint}: Events block is missing required "
            f"field(s) {missing_fields}"
        )

    n_trial_index = int(meta['nTrialIndex'])
    n_initial_time = int(meta['nInitialTime'])
    n_choice_made = int(meta.get('nChoiceMade', 0))
    n_correct_choice = int(meta['nCorrectChoice'])

    n_outcome = int(meta['nOutcome'])
    t_go = int(meta['tGO'])
    # Absent on skipped trials; default to 0.
    t_exit_center = int(meta.get('tExitCenter', 0))
    t_enter_target = int(meta.get('tEnterTarget', 0))
    t_trial_end = int(meta['tTrialEnd'])
    s_token_dirs = meta['sTokenDirs']

    if n_correct_choice in (1, 2):
        try:
            design_directions = parse_token_directions(s_token_dirs)
            sp_design_correct = success_probability_profile(
                design_directions,
                target=n_correct_choice,
            )
        except ValueError as error:
            raise ValueError(
                f"Trial {n_trial_index}: invalid designed token sequence: {error}"
            ) from error
    else:
        sp_design_correct = None

    trial_class_raw = meta.get('sTrialClass', 'x')
    if str(trial_class_raw).lower() not in ('x', 'e', 'a', 'm', 'r'):
        try:
            int(trial_class_raw)
        except ValueError:
            raise ValueError(
                f"Trial {n_trial_index}: unrecognized sTrialClass value "
                f"{trial_class_raw!r} (expected 'x', 'e', 'a', 'm', 'r', or an "
                "integer)"
            )

    token_field_lengths = {
        'nTokenDir': len(n_token_dir_list),
        'tTime': len(t_time_list),
    }
    if len(set(token_field_lengths.values())) != 1:
        raise ValueError(
            f"Trial {n_trial_index}: Tokens.Data field lengths differ: "
            f"{token_field_lengths}"
        )

    token_log_rows = len(t_time_list)
    return {
        'nTrialIndex': n_trial_index,
        'sTrialClassRaw': trial_class_raw,
        'sp_design_correct': sp_design_correct,
        'nInitialTime': n_initial_time,
        'nChoiceMade': n_choice_made,
        'nCorrectChoice': n_correct_choice,
        'tGO': t_go,
        'tExitCenter': t_exit_center,
        'tEnterTarget': t_enter_target,
        'tTrialEnd': t_trial_end,
        'sTokenDirs': s_token_dirs,
        'nTokenDir': n_token_dir_list,
        'tTime': t_time_list,
        'token_log_rows': token_log_rows,
        'token_log_short': token_log_rows == 14,
        'nOutcome': n_outcome,
    }


def parse_tdms_file(file_path: str) -> pd.DataFrame:
    """Parse and validate every ``TrialData`` group in one behavioral TDMS file."""
    tdms_file = TdmsFile(file_path)

    trial_data = []
    missing_events = []
    for group in tdms_file.groups():
        if not group.name.startswith("TrialData"):
            continue
        events_str = group.properties.get('Events', '')
        if not events_str:
            missing_events.append(group.name)
            continue
        try:
            trial_dict = parse_single_trial(events_str)
        except ValueError as error:
            raise ValueError(f"{file_path}: {error}") from error
        trial_data.append(trial_dict)

    if missing_events:
        raise ValueError(
            f"{file_path}: TrialData group(s) with no 'Events' property: "
            f"{missing_events}"
        )
    if not trial_data:
        raise ValueError(f"{file_path}: no TrialData groups with trial data found")

    df = pd.DataFrame(trial_data, columns=RAW_TRIAL_COLUMNS)
    try:
        validate_behavior_table(df, require_classification=False)
    except ValueError as error:
        raise ValueError(f"{file_path}: {error}") from error
    return df
