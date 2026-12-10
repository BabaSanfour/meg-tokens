"""The cluster launchers must stay in step with the CLI they submit.

Every command invoked by a Slurm launcher under ``scripts/`` must parse against
the current CLI, and each ``ssm_*`` launcher name must match the subcommand it
runs.
"""

from __future__ import annotations

import contextlib
import io
import re
import shlex
from pathlib import Path

import pytest

from meg_tokens.cli import build_parser

SCRIPTS = Path(__file__).parents[1] / "scripts"
CLI_MARKER = re.compile(r'(?:meg-tokens|meg_tokens\.cli\.main)"?\s+(--config\b)')
VALUE_ARRAY_RE = re.compile(
    r"((?:--bands|--closed-loop-bands|--buried-cortex-bands"
    r"|--streams|--locks|--conditions|--subjects)\s+)"
    r'"?\$\{[A-Za-z_][A-Za-z0-9_]*\[@\]\}"?'
)
CONDITIONAL_ARRAY_RE = re.compile(
    r'\$\{[A-Za-z_][A-Za-z0-9_]*\[@\]\+"?\$\{[A-Za-z_][A-Za-z0-9_]*\[@\]\}"?\}'
)
OPTIONAL_ARRAY_RE = re.compile(r'"?\$\{[A-Za-z_][A-Za-z0-9_]*\[@\]\}"?')
SCALAR_VAR_RE = re.compile(
    r"\$\{[A-Za-z_][A-Za-z0-9_]*(?:[:?+-][^}]*)?\}|\$[A-Za-z_][A-Za-z0-9_]*|\$\{?[0-9]+\}?"
)

# Values that satisfy the arguments whose shell variable would otherwise be
# substituted with something the parser rejects.
CHOICE_VALUES = {
    "--configuration": "tau_slow",
    "--stream": "dss",
    "--streams": "dss",
    "--bands": "alpha",
    "--closed-loop-bands": "beta",
    "--buried-cortex-bands": "beta",
    "--band": "alpha",
    "--conditions": "fast",
    "--stage": "benchmark-injection",
}

# Domains whose subcommand is dispatched from a shell variable (e.g. "$1").
SUBCOMMAND_EXPANSIONS = {
    "state-space": ("trial-tables", "pca", "geometry"),
}

EXPECTED_MIN_COMMANDS = {
    "state_space.sh": 3,
    "deep_sources_benchmark/_common.sh": 1,
    "deep_sources_benchmark/01_injection.sh": 1,
    "deep_sources_benchmark/02_gamma_map.sh": 1,
    "deep_sources_benchmark/03_controls.sh": 1,
    "deep_sources_benchmark/04_aggregate.sh": 1,
    "deep_sources_benchmark/05_leakage_test.sh": 3,
}


def invocations(script: Path) -> list[list[str]]:
    """Every `meg-tokens` command the script runs, as argv, variables filled in."""
    joined = re.sub(r"\\\n\s*", " ", script.read_text())
    found: list[list[str]] = []
    for line in joined.splitlines():
        line = line.strip()
        if line.startswith("#") or line.startswith("echo"):
            continue
        match = CLI_MARKER.search(line)
        if match is None:
            continue
        command = line[match.start(1) :].split("|")[0].split(")")[0].split(";")[0].strip()
        # Drop empty optional arrays while preserving value-bearing flag arrays.
        command = CONDITIONAL_ARRAY_RE.sub("", command)
        command = VALUE_ARRAY_RE.sub(r"\g<1>3", command)
        command = OPTIONAL_ARRAY_RE.sub("", command)
        command = SCALAR_VAR_RE.sub("3", command)
        argv = shlex.split(command)
        for flag, value in CHOICE_VALUES.items():
            if flag in argv:
                idx = argv.index(flag) + 1
                if idx < len(argv) and argv[idx] == "3":
                    argv[idx] = value
        expanded = [argv]
        for domain, subcommands in SUBCOMMAND_EXPANSIONS.items():
            if domain in argv:
                idx = argv.index(domain) + 1
                if idx < len(argv) and argv[idx] == "3":
                    expanded = [
                        [*argv[:idx], sub, *argv[idx + 1 :]] for sub in subcommands
                    ]
        found.extend(expanded)
    return found


def test_every_scripted_command_is_one_the_cli_accepts():
    seen: dict[str, int] = {}
    for script in sorted(SCRIPTS.rglob("*.sh")):
        rel = script.relative_to(SCRIPTS).as_posix()
        cmds = invocations(script)
        seen[rel] = len(cmds)
        for argv in cmds:
            stderr = io.StringIO()
            try:
                with contextlib.redirect_stderr(stderr):
                    build_parser().parse_args(argv)
            except SystemExit:  # pragma: no cover - only on a real mismatch
                pytest.fail(
                    f"{rel} runs a command the CLI rejects:\n  {stderr.getvalue()}"
                )
    for rel, min_count in EXPECTED_MIN_COMMANDS.items():
        assert seen.get(rel, 0) >= min_count, (
            f"{rel} yielded {seen.get(rel, 0)} commands (expected >= {min_count})"
        )


def test_an_ssm_launcher_is_named_for_the_command_it_submits():
    """`ssm_recovery_aggregate.sh` submits `behavior ssm-recovery-aggregate`.

    Ten launchers differing only in which stage they call are impossible to
    keep straight by reading them, so the name carries the answer.
    """
    for script in sorted(SCRIPTS.glob("ssm_*.sh")):
        expected = script.stem.removesuffix("_array").replace("_", "-")
        commands = {argv[argv.index("behavior") + 1] for argv in invocations(script)}
        # Array launchers also ask the CLI for the subject list to index into.
        assert commands - {"subjects"} == {expected}, f"{script.name} submits {sorted(commands)}"
