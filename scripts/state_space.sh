#!/bin/bash
# Run state-space analysis steps (trial-tables, pca, geometry) from one TOML specification.
# Never run this command directly on a login node; submit via sbatch from a clean git checkout.
#
#   mkdir -p logs
#   EXPECTED_COMMIT=<meg-tokens-sha> COCO_PIPE_EXPECTED_COMMIT=<coco-pipe-sha> \
#       sbatch scripts/state_space.sh /path/to/main.toml
#   EXPECTED_COMMIT=<meg-tokens-sha> COCO_PIPE_EXPECTED_COMMIT=<coco-pipe-sha> \
#       sbatch scripts/state_space.sh /path/to/main.toml pca
#   EXPECTED_COMMIT=<meg-tokens-sha> COCO_PIPE_EXPECTED_COMMIT=<coco-pipe-sha> \
#       MEG_TOKENS_VENV=/path/to/venv sbatch scripts/state_space.sh /path/to/main.toml

#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --job-name=state-space
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/state-space-%j.out

set -euo pipefail

CONFIG="${1:?usage: EXPECTED_COMMIT=<sha> COCO_PIPE_EXPECTED_COMMIT=<sha> sbatch scripts/state_space.sh <config.toml> [all|trial-tables|pca|geometry]}"
STAGE="${2:-all}"
VENV="${MEG_TOKENS_VENV:-./.venv}"
EXPECTED_COMMIT="${EXPECTED_COMMIT:?set EXPECTED_COMMIT to the full meg-tokens git commit hash to run}"
COCO_PIPE_EXPECTED_COMMIT="${COCO_PIPE_EXPECTED_COMMIT:?set COCO_PIPE_EXPECTED_COMMIT to the full coco-pipe git commit hash to run}"

if [ ! -x "${VENV}/bin/python" ]; then
    echo "ERROR: venv python not found or not executable: ${VENV}/bin/python" >&2
    exit 1
fi

# Verify meg-tokens and coco-pipe commits from the code the venv actually imports (not $PWD).
COMMIT_SUMMARY="$("${VENV}/bin/python" -B -P - "$EXPECTED_COMMIT" "$COCO_PIPE_EXPECTED_COMMIT" <<'PY'
import importlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
from urllib.parse import urlparse
from urllib.request import url2pathname


def git_checkout(target: Path):
    def run_git(*args: str):
        try:
            out = subprocess.check_output(
                ["git", "-C", str(target), *args], stderr=subprocess.PIPE, text=True
            ).strip()
        except (OSError, subprocess.CalledProcessError) as exc:
            detail = (
                exc.stderr.strip()
                if isinstance(exc, subprocess.CalledProcessError) and exc.stderr
                else str(exc)
            )
            return None, detail or f"git {' '.join(args)} failed"
        return out, None

    top, err = run_git("rev-parse", "--show-toplevel")
    if top is None:
        return None, None, err
    toplevel = Path(top).resolve()
    if toplevel != target:
        return None, None, f"{target} is not a git checkout root (enclosing repo: {toplevel})"
    commit, err = run_git("rev-parse", "HEAD")
    status, s_err = run_git("status", "--porcelain")
    if commit is None or status is None:
        return None, None, err or s_err or "git inspection failed"
    return commit, status, None


def verify_package(mod_name: str, dist_name: str, expected: str, env_var: str) -> str:
    mod = importlib.import_module(mod_name)
    repo_dir = Path(mod.__file__).resolve().parents[1]
    commit, dirty_out, reason = git_checkout(repo_dir)
    source = "git"

    if commit is None:
        try:
            raw = importlib.metadata.distribution(dist_name).read_text("direct_url.json")
        except importlib.metadata.PackageNotFoundError:
            raw, direct_reason = None, f"distribution {dist_name!r} is not installed"
        else:
            direct_reason = f"distribution {dist_name!r} has no direct_url.json" if not raw else ""

        if raw:
            try:
                data = json.loads(raw)
            except json.JSONDecodeError as exc:
                direct_reason = f"invalid direct_url.json for {dist_name!r}: {exc}"
            else:
                vcs_info = data.get("vcs_info")
                vcs_commit = vcs_info.get("commit_id") if isinstance(vcs_info, dict) else None
                url = data.get("url")
                dir_info = data.get("dir_info")
                is_editable = isinstance(dir_info, dict) and bool(dir_info.get("editable"))
                if vcs_commit:
                    commit, dirty_out, source = str(vcs_commit), "", "direct_url.json"
                elif is_editable and isinstance(url, str) and url.startswith("file://"):
                    target = Path(url2pathname(urlparse(url).path)).resolve()
                    commit, dirty_out, file_err = git_checkout(target)
                    if commit is not None:
                        repo_dir, source = target, "git"
                    else:
                        direct_reason = str(file_err)
                else:
                    direct_reason = f"direct_url.json for {dist_name!r} has no vcs_info.commit_id"
        if commit is None:
            raise SystemExit(
                f"ERROR: could not read {dist_name} commit for imported path {repo_dir} "
                f"({reason}; {direct_reason})"
            )

    if commit != expected:
        raise SystemExit(
            f"ERROR: {dist_name} commit ({commit}, source={source}, path={repo_dir}) "
            f"!= {env_var} ({expected})"
        )
    if dirty_out:
        raise SystemExit(
            f"ERROR: {dist_name} checkout at {repo_dir} has a dirty git working tree:\n{dirty_out}"
        )
    return f"{commit}({source})"


expected_meg, expected_coco = sys.argv[1], sys.argv[2]
meg_summary = verify_package("meg_tokens", "meg-tokens", expected_meg, "EXPECTED_COMMIT")
coco_summary = verify_package("coco_pipe", "coco-pipe", expected_coco, "COCO_PIPE_EXPECTED_COMMIT")
print(f"commit={meg_summary} coco_pipe={coco_summary}")
PY
)"
if [ -z "$COMMIT_SUMMARY" ]; then
    echo "ERROR: commit verification via ${VENV}/bin/python returned empty output" >&2
    exit 1
fi

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
N_JOBS="${SLURM_CPUS_PER_TASK:-1}"

echo "started=$(date --iso-8601=seconds) job=${SLURM_JOB_ID:-local} host=$(hostname)"
echo "config=${CONFIG} stage=${STAGE} venv=${VENV} n_jobs=${N_JOBS} ${COMMIT_SUMMARY}"

run_step() {
    local step="$1"
    echo "=== step=${step} started=$(date --iso-8601=seconds) ==="
    case "$step" in
        trial-tables)
            /usr/bin/time -v ${VENV}/bin/meg-tokens --config "$CONFIG" state-space trial-tables --n-jobs "$N_JOBS"
            ;;
        pca)
            /usr/bin/time -v ${VENV}/bin/meg-tokens --config "$CONFIG" state-space pca --n-jobs "$N_JOBS"
            ;;
        geometry)
            /usr/bin/time -v ${VENV}/bin/meg-tokens --config "$CONFIG" state-space geometry --n-jobs "$N_JOBS"
            ;;
        *)
            echo "Unknown stage: ${step}" >&2
            exit 2
            ;;
    esac
    echo "=== step=${step} finished=$(date --iso-8601=seconds) ==="
}

if [ "$STAGE" = "all" ]; then
    run_step trial-tables
    run_step pca
    run_step geometry
else
    run_step "$STAGE"
fi

echo "finished=$(date --iso-8601=seconds)"
