#!/bin/bash
# Restartable subject × configuration robustness array (3 starts per cell).
# Four configurations and one task per selected subject make failed cells
# independently resubmittable; 12 hours leaves margin above the ~8.4 h
# slowest-task estimate at 8 CPUs.

#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --job-name=ssm-robust-array
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=logs/thura12-robust-%A_%a.out

set -euo pipefail
CONFIG="${1:?usage: sbatch --array=0-127%8 scripts/ssm_robustness_array.sh <config.toml>}"
mapfile -t SUBJECTS < <(./.venv/bin/meg-tokens --config "$CONFIG" behavior subjects)
CONFIGURATIONS=(baseline solver_20ms expanded_bounds nondecision_below_zero)
SUBJECT_INDEX=$((SLURM_ARRAY_TASK_ID / ${#CONFIGURATIONS[@]}))
CONFIG_INDEX=$((SLURM_ARRAY_TASK_ID % ${#CONFIGURATIONS[@]}))
if [ "$SUBJECT_INDEX" -ge "${#SUBJECTS[@]}" ]; then exit 0; fi
SUBJECT="${SUBJECTS[$SUBJECT_INDEX]}"
ROBUSTNESS_CONFIGURATION="${CONFIGURATIONS[$CONFIG_INDEX]}"
echo "started=$(date --iso-8601=seconds) job=${SLURM_JOB_ID} task=${SLURM_ARRAY_TASK_ID} subject=${SUBJECT} configuration=${ROBUSTNESS_CONFIGURATION}"
echo "commit=$(git rev-parse HEAD) dirty=$(git status --porcelain | tr '\n' ';') python=$(./.venv/bin/python --version 2>&1)"
./.venv/bin/meg-tokens --config "$CONFIG" behavior ssm-robustness \
    --subjects "$SUBJECT" \
    --configuration "$ROBUSTNESS_CONFIGURATION" \
    --n-jobs "${SLURM_CPUS_PER_TASK}"
echo "finished=$(date --iso-8601=seconds)"
