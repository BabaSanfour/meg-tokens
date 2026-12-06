#!/bin/bash
# Cohort rebuild array 11: merge band LCMV parts and compute means.
# Originated from /home/hamza97/meg-scratch/cohort_rebuild/scripts/11_lcmv_mrg.sh on fir.
#
#   mkdir -p logs
#   sbatch --array=0-63 scripts/cohort_rebuild/11_lcmv_mrg.sh

#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --job-name=rb-lcmv-mrg
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/rb-lcmv-mrg_%A_%a.out
#SBATCH --error=logs/rb-lcmv-mrg_%A_%a.err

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

read -r SUB STREAM <<< "$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$MAN/tasks_sub_stream.txt")"
echo "[$(date -Is)] rb-lcmv-mrg task=${SLURM_ARRAY_TASK_ID} ${SUB} ${STREAM} commit=$(git -C "$REPO" rev-parse --short HEAD)"
"$PY" -m meg_tokens.cli.main --config "$CFG" meg band-power-merge --variant lcmv --subjects "$SUB" --streams "$STREAM" --locks go decision enter feedback --output-root "$NEW_SCRATCH"
"$PY" -m meg_tokens.cli.main --config "$CFG" meg band-power-means --variant lcmv --subjects "$SUB" --streams "$STREAM" --locks go decision enter feedback --output-root "$NEW_SCRATCH"
echo "[$(date -Is)] DONE rb-lcmv-mrg ${SUB} ${STREAM}"
