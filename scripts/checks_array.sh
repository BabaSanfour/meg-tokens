#!/bin/bash
# Slurm array for the report's checks (meg.md, Checks): cleaning one task per
# subject (32), flicker and inverses one per subject and stream (64). Never run
# this command directly on a login node. Each check gets its own memory; the
# command line overrides the --mem below, which is the largest.
#
#   sbatch --array=0 --mem=12000M scripts/checks_array.sh tokens.toml cleaning      # canary
#   sbatch --array=1-31 --mem=12000M --dependency=afterok:<canary> scripts/checks_array.sh tokens.toml cleaning
#   sbatch --array=0 --mem=8000M scripts/checks_array.sh tokens.toml flicker        # canary
#   sbatch --array=1-63 --mem=8000M --dependency=afterok:<canary> scripts/checks_array.sh tokens.toml flicker
#   sbatch --array=0 --mem=5000M scripts/checks_array.sh tokens.toml inverses       # canary
#   sbatch --array=1-63 --mem=5000M --dependency=afterok:<canary> scripts/checks_array.sh tokens.toml inverses
#
# For flicker and inverses, task i takes subject i // 2 and stream i % 2 (dss,
# then ica); for cleaning, subject i. Measured on fir, one core: cleaning about
# 6 minutes and 7 GB per subject (ten runs, the raw recording at 1200 Hz);
# inverses about 4 minutes and 3.6 GB per run, so about 35 minutes per task.
# Flicker has not been measured: 8000M is a guess with room (one cleaned
# recording at 600 Hz and a regressed copy); set it from the canary's peak
# (GNU time below). Needs the cleaned recordings, epochs, sensor averages and
# source operators. The cohort's summaries and the figures follow
# (scripts/checks.sh).

#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --job-name=checks
#SBATCH --partition=cpubase_bycore_b1
#SBATCH --cpus-per-task=1
#SBATCH --mem=12000M
#SBATCH --time=02:00:00
#SBATCH --output=logs/checks-%A_%a.out

set -euo pipefail

CONFIG="${1:?usage: sbatch --array=... scripts/checks_array.sh <config.toml> <cleaning|flicker|inverses>}"
CHECK="${2:?usage: sbatch --array=... scripts/checks_array.sh <config.toml> <cleaning|flicker|inverses>}"
STREAMS=(dss ica)
mapfile -t SUBJECTS < <(./.venv/bin/meg-tokens --config "$CONFIG" behavior subjects)
if [ "$CHECK" = "cleaning" ]; then
    INDEX=$SLURM_ARRAY_TASK_ID
    STREAM_ARGS=()
else
    INDEX=$((SLURM_ARRAY_TASK_ID / 2))
    STREAM_ARGS=(--streams "${STREAMS[$((SLURM_ARRAY_TASK_ID % 2))]}")
fi
if [ "$INDEX" -ge "${#SUBJECTS[@]}" ]; then
    echo "array index ${SLURM_ARRAY_TASK_ID} outside the ${#SUBJECTS[@]} subjects"
    exit 0
fi
SUBJECT="${SUBJECTS[$INDEX]}"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
echo "started=$(date --iso-8601=seconds) job=${SLURM_JOB_ID} task=${SLURM_ARRAY_TASK_ID} check=${CHECK} subject=${SUBJECT} ${STREAM_ARGS[*]:-}"
echo "commit=$(git rev-parse HEAD) dirty=$(git status --porcelain | tr '\n' ';') host=$(hostname)"

# GNU time logs the task's peak resident memory; sacct's MaxRSS counts page cache.
/usr/bin/time -v ./.venv/bin/meg-tokens --config "$CONFIG" meg checks --check "$CHECK" \
    --subjects "$SUBJECT" "${STREAM_ARGS[@]}"
echo "finished=$(date --iso-8601=seconds)"
