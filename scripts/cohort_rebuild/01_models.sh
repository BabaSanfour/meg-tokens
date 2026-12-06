#!/bin/bash
# Cohort rebuild array 01: noise covariances, BEM and mixed source space per subject.
# Originated from /home/hamza97/meg-scratch/cohort_rebuild/scripts/01_models.sh on fir.
#
#   mkdir -p logs
#   sbatch --array=0-31 scripts/cohort_rebuild/01_models.sh

#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --job-name=rb-models
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/rb-models_%A_%a.out
#SBATCH --error=logs/rb-models_%A_%a.err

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
MAN="${MAN:-/home/hamza97/meg-scratch/cohort_rebuild/manifests}"

SUB=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$MAN/subjects.txt")
echo "[$(date -Is)] rb-models task=${SLURM_ARRAY_TASK_ID} subject=${SUB} commit=$(git -C "$REPO" rev-parse --short HEAD)"
"$PY" -m meg_tokens.cli.main --config "$CFG" meg source-models --subjects "$SUB" --output-root "$NEW_SCRATCH"
echo "[$(date -Is)] DONE rb-models ${SUB}"
