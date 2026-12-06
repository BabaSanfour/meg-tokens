#!/bin/bash
# Cohort rebuild array 14: deep-structure cross-talk and point-spread leakage per subject.
# Originated from /home/hamza97/meg-scratch/cohort_rebuild/scripts/14_leak.sh on fir.
#
#   mkdir -p logs
#   sbatch --array=0-31 scripts/cohort_rebuild/14_leak.sh

#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --job-name=rb-leak
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=logs/rb-leak_%A_%a.out
#SBATCH --error=logs/rb-leak_%A_%a.err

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
NEW_LEAK="${NEW_LEAK:-/scratch/hamza97/meg-rebuild-leakage}"
MAN="${MAN:-/home/hamza97/meg-scratch/cohort_rebuild/manifests}"

SUB=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$MAN/subjects.txt")
echo "[$(date -Is)] rb-leak task=${SLURM_ARRAY_TASK_ID} ${SUB} commit=$(git -C "$REPO" rev-parse --short HEAD)"
"$PY" -m meg_tokens.workflows.leakage --config "$CFG" --subject "$SUB" --bands theta alpha beta gamma highgamma --per-run --out "$NEW_LEAK" --source-root "$NEW_SCRATCH"
echo "[$(date -Is)] DONE rb-leak ${SUB}"
