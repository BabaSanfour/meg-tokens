#!/bin/bash
# Run state-space steps (trial-tables, pca, geometry) from one TOML spec.
# Never run on a login node; submit via sbatch from a clean git checkout:
#   mkdir -p logs
#   EXPECTED_COMMIT=<meg-sha> COCO_PIPE_EXPECTED_COMMIT=<coco-sha> \
#       [MEG_TOKENS_VENV=/path/to/venv] sbatch scripts/state_space.sh <main.toml> [all|trial-tables|pca|geometry]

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

COMMIT_SUMMARY="$("${VENV}/bin/python" -B -P - "$EXPECTED_COMMIT" "$COCO_PIPE_EXPECTED_COMMIT" <<'PY'
from pathlib import Path
import re, sys, coco_pipe
from meg_tokens.io.provenance import runtime_provenance

meg = runtime_provenance(packages=("coco-pipe",))
m = re.search(r"\(git ([0-9a-f]{40})\)", (meg.get("versions") or {}).get("coco-pipe") or "")
coco = {"git_commit": m.group(1), "git_dirty": False} if m else runtime_provenance(
    repo_dir=Path(coco_pipe.__file__).resolve().parents[1]
)
for name, var, info, exp in (
    ("meg-tokens", "EXPECTED_COMMIT", meg, sys.argv[1]),
    ("coco-pipe", "COCO_PIPE_EXPECTED_COMMIT", coco, sys.argv[2]),
):
    if not info.get("git_commit") or info["git_commit"] != exp:
        raise SystemExit(f"ERROR: {name} commit ({info.get('git_commit')}) != {var} ({exp})")
    if info.get("git_dirty"):
        raise SystemExit(f"ERROR: {name} checkout has a dirty git working tree")
print(f"commit={meg['git_commit']} coco_pipe={coco['git_commit']}")
PY
)"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
N_JOBS="${SLURM_CPUS_PER_TASK:-1}"
echo "started=$(date -Iseconds) job=${SLURM_JOB_ID:-local} host=$(hostname)"
echo "config=${CONFIG} stage=${STAGE} venv=${VENV} n_jobs=${N_JOBS} ${COMMIT_SUMMARY}"

run_step() {
    case "$1" in
        trial-tables|pca|geometry)
            echo "=== step=$1 started=$(date -Iseconds) ==="
            /usr/bin/time -v "${VENV}/bin/meg-tokens" --config "$CONFIG" state-space "$1" --n-jobs "$N_JOBS"
            echo "=== step=$1 finished=$(date -Iseconds) ===" ;;
        *) echo "Unknown stage: $1" >&2; exit 2 ;;
    esac
}

case "$STAGE" in
    all) for s in trial-tables pca geometry; do run_step "$s"; done ;;
    *) run_step "$STAGE" ;;
esac
echo "finished=$(date -Iseconds)"
