#!/bin/bash
# Leakage-test & buried-cortex array, cohort aggregation, and file-count inventory.
# Modes: leakage-test (default), buried-cortex, aggregate, inventory.
#
# Submit array (leakage-test or buried-cortex):
#   EXPECTED_COMMIT=<meg-sha> COCO_PIPE_EXPECTED_COMMIT=<coco-sha> \
#     OUT_DIR=/path/to/out BAND=beta \
#     sbatch --array=0-63 scripts/deep_sources_benchmark/05_leakage_test.sh \
#       <config.toml> leakage-test
# Submit aggregation:
#   EXPECTED_COMMIT=<meg-sha> COCO_PIPE_EXPECTED_COMMIT=<coco-sha> \
#     OUT_DIR=/path/to/out CLOSED_LOOP_BANDS="beta gamma" BURIED_CORTEX_BANDS="beta theta" \
#     sbatch scripts/deep_sources_benchmark/05_leakage_test.sh <config.toml> aggregate
# File-count inventory (counts .h5 files without opening them):
#   OUT_DIR=/path/to/out BAND=beta \
#     bash scripts/deep_sources_benchmark/05_leakage_test.sh <config.toml> inventory

#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --job-name=deep-leak
#SBATCH --cpus-per-task=4
#SBATCH --mem=16000M
#SBATCH --time=02:00:00
#SBATCH --output=logs/deep-leak-%A_%a.out

set -euo pipefail
CONFIG="${1:?usage: sbatch scripts/deep_sources_benchmark/05_leakage_test.sh <config.toml> [leakage-test|buried-cortex|aggregate|inventory]}"
MODE="${2:-${MODE:-leakage-test}}"
BAND="${BAND:-beta}"
CLOSED_LOOP_BANDS="${CLOSED_LOOP_BANDS-beta gamma}"
BURIED_CORTEX_BANDS="${BURIED_CORTEX_BANDS-beta theta}"
REPO="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
source "${REPO}/scripts/deep_sources_benchmark/_common.sh"

if [ "$MODE" = "inventory" ]; then
    : "${OUT_DIR:?OUT_DIR must be set for inventory}"
    for subdir in closed_loop buried_cortex; do
        dir="$OUT_DIR/$subdir"
        count=0
        if [ -d "$dir" ]; then
            count="$(
                find "$dir" -maxdepth 1 -type f -name "sub-*_proc-*_band-${BAND}_*.h5" \
                    | wc -l | tr -d '[:space:]'
            )"
        fi
        printf '%s\tband=%s\tpresent=%d\n' "$subdir" "$BAND" "$count"
    done
    exit 0
fi

setup_blas_threads
require_safe_out_dir
require_verified_benchmark_dir
COMMIT_SUMMARY="$(verify_clean_commits)"

echo "started=$(date -Iseconds) job=${SLURM_JOB_ID:-local} task=${SLURM_ARRAY_TASK_ID:-0} host=$(hostname)"
echo "config=${CONFIG} mode=${MODE} benchmark_dir=${BENCHMARK_DIR} out_dir=${OUT_DIR} ${COMMIT_SUMMARY}"

case "$MODE" in
    leakage-test)
        decode_task_id leakage-test
        echo "subject=${SUB} stream=${STREAM} band=${BAND} n_jobs=${N_JOBS}"
        /usr/bin/time -v "${VENV}/bin/meg-tokens" \
            --config "$CONFIG" deep-sources leakage-test \
            --subjects "$SUB" --stream "$STREAM" --band "$BAND" \
            --benchmark-dir "$BENCHMARK_DIR" --out-dir "$OUT_DIR" --n-jobs "$N_JOBS"
        ;;
    buried-cortex)
        decode_task_id buried-cortex
        echo "subject=${SUB} stream=${STREAM} band=${BAND} n_jobs=${N_JOBS}"
        /usr/bin/time -v "${VENV}/bin/meg-tokens" \
            --config "$CONFIG" deep-sources buried-cortex \
            --subjects "$SUB" --stream "$STREAM" --band "$BAND" \
            --benchmark-dir "$BENCHMARK_DIR" --out-dir "$OUT_DIR" --n-jobs "$N_JOBS"
        ;;
    aggregate)
        read -r -a cl_band_list <<< "${CLOSED_LOOP_BANDS//,/ }"
        read -r -a bc_band_list <<< "${BURIED_CORTEX_BANDS//,/ }"
        echo "closed_loop_bands=${cl_band_list[*]:-(none)} buried_cortex_bands=${bc_band_list[*]:-(none)}"
        /usr/bin/time -v "${VENV}/bin/meg-tokens" \
            --config "$CONFIG" deep-sources leakage-test-aggregate \
            --benchmark-dir "$BENCHMARK_DIR" --out-dir "$OUT_DIR" \
            --closed-loop-bands ${cl_band_list[@]+"${cl_band_list[@]}"} \
            --buried-cortex-bands ${bc_band_list[@]+"${bc_band_list[@]}"}
        ;;
    *)
        echo "ERROR: unknown mode '$MODE' (expected leakage-test, buried-cortex, aggregate, inventory)" >&2
        exit 2
        ;;
esac

echo "finished=$(date -Iseconds)"
