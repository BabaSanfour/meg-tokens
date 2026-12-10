#!/bin/bash
# Cortex-only null blocks and 76 deep-dipole injections (subjects x streams x BANDS).
# Never run on a login node; submit via sbatch from a clean git checkout:
#   mkdir -p logs
#   EXPECTED_COMMIT=<meg-sha> COCO_PIPE_EXPECTED_COMMIT=<coco-sha> OUT_DIR=/path/to/out \
#     sbatch --array=0-N scripts/deep_sources_benchmark/01_injection.sh <config.toml>

#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --job-name=deep-inj
#SBATCH --cpus-per-task=4
#SBATCH --mem=16000M
#SBATCH --time=02:00:00
#SBATCH --output=logs/deep-inj-%A_%a.out

set -euo pipefail
CONFIG="${1:?usage: sbatch --array=0-N scripts/deep_sources_benchmark/01_injection.sh <config.toml>}"
REPO="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
source "${REPO}/scripts/deep_sources_benchmark/_common.sh"

setup_blas_threads
require_safe_out_dir
COMMIT_SUMMARY="$(verify_clean_commits)"
decode_task_id benchmark-injection

echo "started=$(date -Iseconds) job=${SLURM_JOB_ID:-local} task=${SLURM_ARRAY_TASK_ID} host=$(hostname)"
echo "config=${CONFIG} subject=${SUB} stream=${STREAM} band=${BAND} n_jobs=${N_JOBS} ${COMMIT_SUMMARY}"

/usr/bin/time -v "${VENV}/bin/meg-tokens" \
    --config "$CONFIG" deep-sources benchmark-injection \
    --subjects "$SUB" --stream "$STREAM" --band "$BAND" \
    --out-dir "$OUT_DIR" --n-jobs "$N_JOBS"

echo "finished=$(date -Iseconds)"
