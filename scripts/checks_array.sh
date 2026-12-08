#!/bin/bash
# Slurm array for the report's cleaning checks (meg.md, Checks): one task per
# subject (32). Never run this command directly on a login node.
#
#   mkdir -p logs
#   sbatch --array=0 scripts/checks_array.sh tokens.toml                        # single-subject check
#   sbatch --array=1-31 --dependency=afterok:<first_job_id> scripts/checks_array.sh tokens.toml
#
# Task i takes subject i. Measured on fir, one core: about 6 minutes and 7 GB
# per subject (ten runs, the raw recording at 1200 Hz). Needs the cleaned
# recordings. The cohort's summaries and the figures follow (scripts/checks.sh).

#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --job-name=checks
#SBATCH --partition=cpubase_bycore_b1
#SBATCH --cpus-per-task=1
#SBATCH --mem=12000M
#SBATCH --time=02:00:00
#SBATCH --output=logs/checks-%A_%a.out

set -euo pipefail

CONFIG="${1:?usage: sbatch --array=0-31 scripts/checks_array.sh <config.toml>}"
mapfile -t SUBJECTS < <(./.venv/bin/meg-tokens --config "$CONFIG" behavior subjects)
INDEX=$SLURM_ARRAY_TASK_ID
if [ "$INDEX" -ge "${#SUBJECTS[@]}" ]; then
    echo "array index ${SLURM_ARRAY_TASK_ID} outside the ${#SUBJECTS[@]} subjects"
    exit 0
fi
SUBJECT="${SUBJECTS[$INDEX]}"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
echo "started=$(date --iso-8601=seconds) job=${SLURM_JOB_ID} task=${SLURM_ARRAY_TASK_ID} subject=${SUBJECT}"
echo "commit=$(git rev-parse HEAD) dirty=$(git status --porcelain | tr '\n' ';') host=$(hostname)"

# GNU time logs the task's peak resident memory; sacct's MaxRSS counts page cache.
/usr/bin/time -v ./.venv/bin/meg-tokens --config "$CONFIG" meg checks --check cleaning \
    --subjects "$SUBJECT"
echo "finished=$(date --iso-8601=seconds)"
