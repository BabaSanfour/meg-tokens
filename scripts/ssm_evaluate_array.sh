#!/bin/bash
# Per-subject held-out evaluation (3 folds x 3 starts). Run after
# ssm_aggregate.sh, then submit ssm_evaluate_aggregate.sh to validate and merge
# these outputs. Outputs are subject-scoped, so tasks run in parallel without
# path collisions.

#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --job-name=ssm-eval-array
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
# Each subject's training-fold fits (models x conditions x folds x 3 starts)
# run in parallel on the allocated CPUs (--n-jobs); 18 hours leaves margin
# above the ~12.6 h slowest-subject estimate.
#SBATCH --time=18:00:00
#SBATCH --output=logs/thura12-eval-%A_%a.out

set -euo pipefail
CONFIG="${1:?usage: sbatch --array=0-N scripts/ssm_evaluate_array.sh <config.toml>}"
mapfile -t SUBJECTS < <(./.venv/bin/meg-tokens --config "$CONFIG" behavior subjects)
if [ "${SLURM_ARRAY_TASK_ID}" -ge "${#SUBJECTS[@]}" ]; then exit 0; fi
SUBJECT="${SUBJECTS[$SLURM_ARRAY_TASK_ID]}"
echo "started=$(date --iso-8601=seconds) job=${SLURM_JOB_ID} subject=${SUBJECT} commit=$(git rev-parse HEAD) dirty=$(git status --porcelain | tr '\n' ';')"
./.venv/bin/meg-tokens --config "$CONFIG" behavior ssm-evaluate \
    --subjects "$SUBJECT" --folds 3 \
    --n-jobs "${SLURM_CPUS_PER_TASK}"
echo "finished=$(date --iso-8601=seconds)"
