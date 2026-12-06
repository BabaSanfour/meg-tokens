#!/bin/bash
# Cohort rebuild array 07: single-trial induced sLORETA band power (task responses regressed out).
# Originated from /home/hamza97/meg-scratch/cohort_rebuild/scripts/07_bp_ind.sh on fir.
#
#   mkdir -p logs
#   sbatch --array=0-511 scripts/cohort_rebuild/07_bp_ind.sh

#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --job-name=rb-bp-ind
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/rb-bp-ind_%A_%a.out
#SBATCH --error=logs/rb-bp-ind_%A_%a.err

set -euo pipefail
REPO="${REPO:-$(pwd)}"
if [ -n "${EXPECTED_COMMIT:-}" ]; then
  ACTUAL=$(git -C "$REPO" rev-parse --short HEAD)
  if [ "$ACTUAL" != "$EXPECTED_COMMIT" ]; then
    echo "ERROR: expected commit $EXPECTED_COMMIT, found $ACTUAL" >&2
    exit 1
  fi
  if [ -n "$(git -C "$REPO" status --porcelain)" ]; then
    echo "ERROR: dirty working tree in $REPO" >&2
    exit 1
  fi
fi
export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
PY="${PY:-/home/hamza97/meg-tokens/.venv/bin/python}"
CFG="${CFG:-/home/hamza97/meg-tokens/tokens.toml}"
NEW_SCRATCH="${NEW_SCRATCH:-/scratch/hamza97/meg-rebuild/BIDS}"
NEW_PROJ="${NEW_PROJ:-/home/hamza97/projects/rrg-kjerbi/hamza97/meg-rebuild/BIDS}"
MAN="${MAN:-/home/hamza97/meg-scratch/cohort_rebuild/manifests}"

read -r SUB RUN COND STREAM <<< "$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$MAN/tasks_bp.txt")"
echo "[$(date -Is)] rb-bp-ind task=${SLURM_ARRAY_TASK_ID} ${SUB} run=${RUN} cond=${COND} stream=${STREAM} commit=$(git -C "$REPO" rev-parse --short HEAD)"
"$PY" -m meg_tokens.cli.main --config "$CFG" meg band-power --subjects "$SUB" --run "$RUN" --condition "$COND" --stream "$STREAM" --induced --locks go decision enter feedback --source-root "$NEW_SCRATCH" --output-root "$NEW_SCRATCH" --fsaverage-root "$NEW_PROJ" --n-jobs 1
echo "[$(date -Is)] DONE rb-bp-ind ${SUB} ${COND}${RUN} ${STREAM}"
