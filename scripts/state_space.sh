#!/bin/bash
# Run state-space steps (trial-tables, pca, geometry) from one TOML spec.
# Never run on a login node; submit via sbatch from a clean git checkout:
#   mkdir -p logs
#   EXPECTED_COMMIT=<meg-sha> COCO_PIPE_EXPECTED_COMMIT=<coco-sha> \
#     sbatch scripts/state_space.sh <config.toml> [all|trial-tables|pca|geometry]

# Steps pca and geometry completed at 64G on fir; resize from batch-step sacct MaxRSS x 1.5.

#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --job-name=state-space
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/state-space-%j.out

set -euo pipefail
CONFIG="${1:?usage: sbatch scripts/state_space.sh <config.toml> [all|trial-tables|pca|geometry]}"
STAGE="${2:-all}"
VENV="${MEG_TOKENS_VENV:-./.venv}"
EXPECTED_COMMIT="${EXPECTED_COMMIT:?set EXPECTED_COMMIT to the meg-tokens commit hash}"
COCO_PIPE_EXPECTED_COMMIT="${COCO_PIPE_EXPECTED_COMMIT:?set COCO_PIPE_EXPECTED_COMMIT hash}"
if [ ! -x "${VENV}/bin/python" ]; then
    echo "ERROR: venv python not found or not executable: ${VENV}/bin/python" >&2
    exit 1
fi
COMMIT_SUMMARY="$("${VENV}/bin/python" -B -P - \
    "$EXPECTED_COMMIT" "$COCO_PIPE_EXPECTED_COMMIT" <<'PY'
import re
import sys
from meg_tokens.io.provenance import runtime_provenance
meg = runtime_provenance(packages=("coco-pipe",))
meg_sha = meg["git_commit"]
if meg_sha != sys.argv[1]:
    raise SystemExit(f"ERROR: meg-tokens commit ({meg_sha}) != EXPECTED_COMMIT ({sys.argv[1]})")
if meg.get("git_dirty"):
    raise SystemExit("ERROR: meg-tokens checkout has a dirty git working tree")
ver = meg["versions"]["coco-pipe"]
match = re.search(r"\(git ([0-9a-f]{40})\)", str(ver))
if not match:
    raise SystemExit(f"ERROR: coco-pipe version lacks a git commit hash: {ver!r}")
coco_sha = match.group(1)
if coco_sha != sys.argv[2]:
    raise SystemExit(
        f"ERROR: coco-pipe commit ({coco_sha}) != COCO_PIPE_EXPECTED_COMMIT ({sys.argv[2]})"
    )
print(f"commit={meg_sha} coco_pipe={coco_sha}")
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
            /usr/bin/time -v "${VENV}/bin/meg-tokens" \
                --config "$CONFIG" state-space "$1" --n-jobs "$N_JOBS"
            echo "=== step=$1 finished=$(date -Iseconds) ===" ;;
        *) echo "Unknown stage: $1" >&2; exit 2 ;;
    esac
}
case "$STAGE" in
    all) for s in trial-tables pca geometry; do run_step "$s"; done ;;
    *) run_step "$STAGE" ;;
esac
echo "finished=$(date -Iseconds)"
