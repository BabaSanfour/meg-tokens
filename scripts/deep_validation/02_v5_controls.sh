#!/bin/bash
# V5 buried (insula) and medial (pre-SMA, mid-cingulate) cortex controls array
# (default beta, 32 subjects x 2 streams = 64 tasks).
#
#   mkdir -p /scratch/hamza97/meg-deep-validation/logs
#   EXPECTED_COMMIT=<hash> sbatch --export=ALL scripts/deep_validation/02_v5_controls.sh

#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --job-name=dv-v5ctrl
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --array=0-63
#SBATCH --output=/scratch/hamza97/meg-deep-validation/logs/dv-v5ctrl_%A_%a.out
#SBATCH --error=/scratch/hamza97/meg-deep-validation/logs/dv-v5ctrl_%A_%a.err

set -euo pipefail
REPO="${REPO:-/home/hamza97/meg-tokens}"
if [ -z "${EXPECTED_COMMIT:-}" ]; then
  echo "ERROR: EXPECTED_COMMIT must be set to the expected short git commit hash" >&2
  exit 1
fi
ACTUAL_FULL=$(git -C "$REPO" rev-parse HEAD)
EXPECTED_FULL=$(git -C "$REPO" rev-parse --verify "${EXPECTED_COMMIT}^{commit}")
if [ "$ACTUAL_FULL" != "$EXPECTED_FULL" ]; then
  echo "ERROR: expected commit $EXPECTED_COMMIT ($EXPECTED_FULL), found $ACTUAL_FULL" >&2
  exit 1
fi
if [ -n "$(git -C "$REPO" status --porcelain)" ]; then
  echo "ERROR: dirty working tree in $REPO" >&2
  exit 1
fi
export PYTHONPATH="${REPO}${PYTHONPATH:+:${PYTHONPATH}}"
CPUS="${SLURM_CPUS_PER_TASK:-4}"
export OMP_NUM_THREADS="$CPUS"
export OPENBLAS_NUM_THREADS="$CPUS"
export MKL_NUM_THREADS="$CPUS"
export NUMEXPR_NUM_THREADS="$CPUS"
PY="${PY:-/home/hamza97/meg-tokens/.venv/bin/python}"
CFG="${CFG:-/home/hamza97/meg-tokens/tokens.toml}"
OUT_DIR="${OUT_DIR:-/scratch/hamza97/meg-deep-validation}"
CP4_DIR="${CP4_DIR:-/scratch/hamza97/meg-checkpoint4}"
BAND="${BAND:-beta}"
mkdir -p "$OUT_DIR/logs"

SUBJECTS=(
  H01 H02 H03 H04 H05 H06 H07 H08
  H09 H10 H11 H12 H13 H14 H15 H16
  H17 H18 H19 H20 H21 H22 H23 H24
  H25 H26 H27 H28 H29 H30 H31 H32
)
STREAMS=(dss ica)

TASK_ID="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID must be set (submit via sbatch)}"
SUB_IDX=$((TASK_ID / 2))
STR_IDX=$((TASK_ID % 2))
SUB="${SUBJECTS[$SUB_IDX]}"
STREAM="${STREAMS[$STR_IDX]}"

/usr/bin/time -v "$PY" -m meg_tokens.cli.main --config "$CFG" meg deep-validation v5-controls \
  --subject "$SUB" --stream "$STREAM" --band "$BAND" \
  --cp4-dir "$CP4_DIR" --out-dir "$OUT_DIR"
