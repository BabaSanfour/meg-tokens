#!/bin/bash
# Blind canary for closed-loop validation and V5 buried-cortex controls (default H01, dss, beta).

#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --job-name=dv-canary
#SBATCH --cpus-per-task=4
#SBATCH --mem=16000M
#SBATCH --time=00:25:00
#SBATCH --output=/scratch/hamza97/meg-deep-validation/logs/dv-canary_%j.out
#SBATCH --error=/scratch/hamza97/meg-deep-validation/logs/dv-canary_%j.err

OUT_DIR="${OUT_DIR:-/scratch/hamza97/meg-deep-validation}"
source "${REPO:-/home/hamza97/meg-tokens}/scripts/_slurm_common.sh"
SUBJECT="${SUBJECT:-H01}"
STREAM="${STREAM:-dss}"
BAND="${BAND:-beta}"
CANARY_DIR="${OUT_DIR}/canary"
mkdir -p "$CANARY_DIR"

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
