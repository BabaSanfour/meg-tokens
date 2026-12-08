#!/bin/bash
# Run state-space analysis steps (trial-tables, pca, geometry) from one TOML specification.
# Never run this command directly on a login node; submit via sbatch from a clean git checkout.
#
#   EXPECTED_COMMIT=<meg-tokens-sha> COCO_PIPE_EXPECTED_COMMIT=<coco-pipe-sha> \
#       sbatch scripts/state_space.sh /path/to/main.toml
#   EXPECTED_COMMIT=<meg-tokens-sha> COCO_PIPE_EXPECTED_COMMIT=<coco-pipe-sha> \
#       sbatch scripts/state_space.sh /path/to/main.toml pca
#   EXPECTED_COMMIT=<meg-tokens-sha> COCO_PIPE_EXPECTED_COMMIT=<coco-pipe-sha> \
#       MEG_TOKENS_VENV=/path/to/venv sbatch scripts/state_space.sh /path/to/main.toml

#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --job-name=state-space
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/state-space-%j.out

set -euo pipefail

CONFIG="${1:?usage: EXPECTED_COMMIT=<sha> COCO_PIPE_EXPECTED_COMMIT=<sha> sbatch scripts/state_space.sh <config.toml> [all|trial-tables|pca|geometry]}"
STAGE="${2:-all}"
VENV="${MEG_TOKENS_VENV:-./.venv}"
EXPECTED_COMMIT="${EXPECTED_COMMIT:?set EXPECTED_COMMIT to the full meg-tokens git commit hash to run}"
COCO_PIPE_EXPECTED_COMMIT="${COCO_PIPE_EXPECTED_COMMIT:?set COCO_PIPE_EXPECTED_COMMIT to the full coco-pipe git commit hash to run}"

# Refuse to run unless meg-tokens is a clean git checkout at EXPECTED_COMMIT.
if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    echo "ERROR: refusing to run outside a git checkout" >&2
    exit 1
fi
HEAD_COMMIT="$(git rev-parse HEAD)"
if [ "$HEAD_COMMIT" != "$EXPECTED_COMMIT" ]; then
    echo "ERROR: HEAD (${HEAD_COMMIT}) does not match EXPECTED_COMMIT (${EXPECTED_COMMIT})" >&2
    exit 1
fi
DIRTY="$(git status --porcelain)"
if [ -n "$DIRTY" ]; then
    echo "ERROR: refusing to run with a dirty git working tree:" >&2
    echo "$DIRTY" >&2
    exit 1
fi

# Verify coco-pipe commit via meg_tokens.io.collect_step_git.
COCO_INFO="$("${VENV}/bin/python" -c '
from meg_tokens.io import collect_step_git
info = collect_step_git()["coco_pipe"]
source = info["source"] or "missing"
commit = info["commit"] or ""
dirty = int(bool(info["dirty"]))
path = info["path"]
print(f"{source}\t{commit}\t{dirty}\t{path}")
')"
IFS=$'\t' read -r COCO_SRC COCO_HEAD COCO_DIRTY COCO_DIR <<< "$COCO_INFO"
if [ -z "$COCO_HEAD" ]; then
    echo "ERROR: could not read coco-pipe commit from git or direct_url.json (${COCO_DIR})" >&2
    exit 1
fi
if [ "$COCO_HEAD" != "$COCO_PIPE_EXPECTED_COMMIT" ]; then
    echo "ERROR: coco-pipe commit (${COCO_HEAD}, source=${COCO_SRC}) != COCO_PIPE_EXPECTED_COMMIT (${COCO_PIPE_EXPECTED_COMMIT})" >&2
    exit 1
fi
if [ "$COCO_DIRTY" != "0" ]; then
    echo "ERROR: coco-pipe checkout at ${COCO_DIR} has a dirty git working tree" >&2
    exit 1
fi

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
N_JOBS="${SLURM_CPUS_PER_TASK:-1}"

echo "started=$(date --iso-8601=seconds) job=${SLURM_JOB_ID:-local} host=$(hostname)"
echo "config=${CONFIG} stage=${STAGE} venv=${VENV} n_jobs=${N_JOBS} commit=${HEAD_COMMIT} coco_pipe=${COCO_HEAD}(${COCO_SRC})"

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
