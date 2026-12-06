#!/bin/bash
# Cohort rebuild step 15: summarise cohort deep-structure leakage JSONs.
# Originated from /home/hamza97/meg-scratch/cohort_rebuild/scripts/15_leak_sum.sh on fir.
#
#   mkdir -p logs
#   sbatch scripts/cohort_rebuild/15_leak_sum.sh

#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --job-name=rb-leak-sum
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=logs/rb-leak-sum_%A_%a.out
#SBATCH --error=logs/rb-leak-sum_%A_%a.err

set -euo pipefail
REPO="${REPO:-/home/hamza97/meg-tokens}"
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
NEW_LEAK="${NEW_LEAK:-/scratch/hamza97/meg-tokens/leakage}"

echo "[$(date -Is)] rb-leak-sum commit=$(git -C "$REPO" rev-parse --short HEAD)"
"$PY" -m meg_tokens.cli.main --config "$CFG" meg leakage --summary "$NEW_LEAK" --out "$NEW_LEAK/summary.json"
echo "[$(date -Is)] DONE rb-leak-sum"
