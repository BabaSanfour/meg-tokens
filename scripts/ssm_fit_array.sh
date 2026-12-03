#!/bin/bash
# Restartable Slurm array for the sequential-sampling model fits (every model in the config).
# Never run this command directly on a login node.
#
#   sbatch --array=0-95%24 scripts/ssm_fit_array.sh tokens.toml 3
#
# One task per subject and condition (task // 3 is the subject, task % 3 the
# condition all/fast/slow), as in the v3 run: one subject's 14 models x 3
# conditions x 3 starts do not fit in one task's wall-clock limit. Each task
# owns one subject-condition's output paths; requeue a failed task with the
# same array index.

#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --job-name=ssm-fit
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=1G
#SBATCH --time=12:00:00
#SBATCH --output=logs/thura12-fit-%A_%a.out

set -euo pipefail

CONFIG="${1:?usage: sbatch --array=0-N scripts/ssm_fit_array.sh <config.toml> [n_starts]}"
N_STARTS="${2:-3}"
if [ "$N_STARTS" -lt 3 ]; then
    echo "production mechanistic fit array requires at least three optimizer starts" >&2
    exit 2
fi

mapfile -t SUBJECTS < <(./.venv/bin/meg-tokens --config "$CONFIG" behavior subjects)
CONDITIONS=(all fast slow)
SUBJECT_INDEX=$((SLURM_ARRAY_TASK_ID / 3))
if [ "${SUBJECT_INDEX}" -ge "${#SUBJECTS[@]}" ]; then
    echo "array index ${SLURM_ARRAY_TASK_ID} outside ${#SUBJECTS[@]} subjects x 3 conditions"
    exit 0
fi

SUBJECT="${SUBJECTS[$SUBJECT_INDEX]}"
CONDITION="${CONDITIONS[$((SLURM_ARRAY_TASK_ID % 3))]}"
echo "started=$(date --iso-8601=seconds) job=${SLURM_JOB_ID} task=${SLURM_ARRAY_TASK_ID} subject=${SUBJECT} condition=${CONDITION}"
echo "commit=$(git rev-parse HEAD) dirty=$(git status --porcelain | tr '\n' ';') host=$(hostname) python=$(./.venv/bin/python --version 2>&1)"
echo "command=meg-tokens --config ${CONFIG} behavior ssm-fit --subjects ${SUBJECT} --conditions ${CONDITION} --n-starts ${N_STARTS} --n-jobs ${SLURM_CPUS_PER_TASK}"

./.venv/bin/meg-tokens --config "$CONFIG" behavior ssm-fit \
    --subjects "$SUBJECT" \
    --conditions "$CONDITION" \
    --n-starts "$N_STARTS" \
    --n-jobs "${SLURM_CPUS_PER_TASK}"

echo "finished=$(date --iso-8601=seconds)"
