#!/bin/bash
# Checkpoint 4 array A3b: Omitted-structure and nearest-cortex literature controls
# for the 3 new bands (theta, gamma, highgamma)
# across 4 control subjects (H01, H04, H13, H26) x 2 streams x 3 bands = 24 tasks.
#
#   mkdir -p /scratch/hamza97/meg-checkpoint4/logs
#   sbatch scripts/checkpoint4/03b_ctrl_new_bands.sh

#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --job-name=cp4-ctrl-new
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --array=0-23
#SBATCH --output=/scratch/hamza97/meg-checkpoint4/logs/cp4-ctrl-new_%A_%a.out
#SBATCH --error=/scratch/hamza97/meg-checkpoint4/logs/cp4-ctrl-new_%A_%a.err

set -euo pipefail
REPO="${REPO:-/home/hamza97/meg-tokens}"
if [ -z "${EXPECTED_COMMIT:-}" ]; then
  echo "ERROR: EXPECTED_COMMIT must be set to the expected short git commit hash" >&2
  exit 1
fi
ACTUAL=$(git -C "$REPO" rev-parse --short HEAD)
if [ "$ACTUAL" != "$EXPECTED_COMMIT" ]; then
  echo "ERROR: expected commit $EXPECTED_COMMIT, found $ACTUAL" >&2
  exit 1
fi
if [ -n "$(git -C "$REPO" status --porcelain)" ]; then
  echo "ERROR: dirty working tree in $REPO" >&2
  exit 1
fi
export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
PY="${PY:-/home/hamza97/meg-tokens/.venv/bin/python}"
CFG="${CFG:-/home/hamza97/meg-tokens/tokens.toml}"
OUT_DIR="${OUT_DIR:-/scratch/hamza97/meg-checkpoint4}"
mkdir -p "$OUT_DIR/logs"

SUBJECTS=(H01 H04 H13 H26)
STREAMS=(dss ica)
BANDS=(theta gamma highgamma)

SUB_IDX=$((SLURM_ARRAY_TASK_ID / 6))
REM=$((SLURM_ARRAY_TASK_ID % 6))
STR_IDX=$((REM / 3))
BAND_IDX=$((REM % 3))

SUB="${SUBJECTS[$SUB_IDX]}"
STREAM="${STREAMS[$STR_IDX]}"
BAND="${BANDS[$BAND_IDX]}"

echo "[$(date -Is)] cp4-ctrl-new task=${SLURM_ARRAY_TASK_ID} subject=${SUB} stream=${STREAM} band=${BAND} commit=$(git -C "$REPO" rev-parse --short HEAD)"
/usr/bin/time -v "$PY" -m meg_tokens.cli.main --config "$CFG" meg deep-validation ctrl \
  --subject "$SUB" --stream "$STREAM" --band "$BAND" --out-dir "$OUT_DIR"
echo "[$(date -Is)] DONE cp4-ctrl-new ${SUB} ${STREAM} ${BAND}"
