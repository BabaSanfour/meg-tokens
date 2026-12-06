#!/bin/bash
# Cohort rebuild array 10: single-trial band LCMV beamformer power (max-power orientation, pooled covariance).
# Originated from /home/hamza97/meg-scratch/cohort_rebuild/scripts/10_lcmv.sh on fir.
#
#   mkdir -p logs
#   sbatch --array=0-319 scripts/cohort_rebuild/10_lcmv.sh

#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --job-name=rb-lcmv
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=logs/rb-lcmv_%A_%a.out
#SBATCH --error=logs/rb-lcmv_%A_%a.err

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

read -r SUB STREAM BAND <<< "$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$MAN/tasks_sub_stream_band.txt")"
echo "[$(date -Is)] rb-lcmv task=${SLURM_ARRAY_TASK_ID} ${SUB} ${STREAM} ${BAND} commit=$(git -C "$REPO" rev-parse --short HEAD)"
"$PY" -m meg_tokens.workflows.beamformer_power --config "$CFG" --subject "$SUB" --stream "$STREAM" --band "$BAND" --locks go decision enter feedback --source-root "$NEW_SCRATCH" --output-root "$NEW_SCRATCH" --n-jobs 1
echo "[$(date -Is)] DONE rb-lcmv ${SUB} ${STREAM} ${BAND}"
