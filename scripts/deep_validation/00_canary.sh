#!/bin/bash
# Blind canary for closed-loop validation (H01, DSS, beta: 1 null + 1 20 nAm cerebellum)
# and V5 buried-cortex control (H01, DSS, beta: 1 null + 1 L_AVI insula injection).
#
#   mkdir -p /scratch/hamza97/meg-deep-validation/logs
#   EXPECTED_COMMIT=<hash> sbatch --export=ALL scripts/deep_validation/00_canary.sh

#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --job-name=dv-canary
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:25:00
#SBATCH --output=/scratch/hamza97/meg-deep-validation/logs/dv-canary_%j.out
#SBATCH --error=/scratch/hamza97/meg-deep-validation/logs/dv-canary_%j.err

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
SUBJECT="${SUBJECT:-H01}"
STREAM="${STREAM:-dss}"
BAND="${BAND:-beta}"
CANARY_DIR="${OUT_DIR}/canary"
mkdir -p "$OUT_DIR/logs" "$CANARY_DIR"

echo "=== Closed-loop canary: ${SUBJECT} ${STREAM} ${BAND} ==="
/usr/bin/time -v "$PY" -m meg_tokens.cli.main --config "$CFG" meg deep-validation closed-loop \
  --subject "$SUBJECT" --stream "$STREAM" --band "$BAND" --tier canary \
  --cp4-dir "$CP4_DIR" --out-dir "$CANARY_DIR"

echo "=== V5 buried-cortex canary: ${SUBJECT} ${STREAM} ${BAND} ==="
/usr/bin/time -v "$PY" -m meg_tokens.cli.main --config "$CFG" meg deep-validation v5-controls \
  --subject "$SUBJECT" --stream "$STREAM" --band "$BAND" --canary \
  --cp4-dir "$CP4_DIR" --out-dir "$CANARY_DIR"

echo "=== Blind integrity check ==="
"$PY" -m meg_tokens.cli.main --config "$CFG" meg deep-validation check-blind \
  --subject "$SUBJECT" --stream "$STREAM" --band "$BAND" --tier canary --canary \
  --out-dir "$CANARY_DIR"
