#!/bin/bash
# Cohort aggregation, decision-rule evaluation, tables, and figures.
# Reads from verified read-only BENCHMARK_DIR and writes report/ into OUT_DIR.
# Never run on a login node; submit via sbatch from a clean git checkout:
#   mkdir -p logs
#   EXPECTED_COMMIT=<meg-sha> COCO_PIPE_EXPECTED_COMMIT=<coco-sha> OUT_DIR=/path/to/out \
#     sbatch scripts/deep_sources_benchmark/04_aggregate.sh <config.toml>

#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --job-name=deep-agg
#SBATCH --cpus-per-task=4
#SBATCH --mem=16000M
#SBATCH --time=00:20:00
#SBATCH --output=logs/deep-agg-%j.out

set -euo pipefail
CONFIG="${1:?usage: sbatch scripts/deep_sources_benchmark/04_aggregate.sh <config.toml>}"
REPO="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
source "${REPO}/scripts/deep_sources_benchmark/_common.sh"

setup_blas_threads
require_safe_out_dir
require_verified_benchmark_dir
COMMIT_SUMMARY="$(verify_clean_commits)"

echo "started=$(date -Iseconds) job=${SLURM_JOB_ID:-local} host=$(hostname)"
echo "config=${CONFIG} benchmark_dir=${BENCHMARK_DIR} out_dir=${OUT_DIR} ${COMMIT_SUMMARY}"

/usr/bin/time -v "${VENV}/bin/meg-tokens" \
    --config "$CONFIG" deep-sources benchmark-aggregate \
    --benchmark-dir "$BENCHMARK_DIR" --out-dir "$OUT_DIR"

echo "finished=$(date -Iseconds)"
