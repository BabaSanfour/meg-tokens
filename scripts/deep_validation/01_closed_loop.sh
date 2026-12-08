#!/bin/bash
# Closed-loop validation array (default Tier 1d, beta, 32 subjects x 2 streams = 64 tasks).

#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --job-name=dv-cloop
#SBATCH --cpus-per-task=4
#SBATCH --mem=16000M
#SBATCH --time=01:00:00
#SBATCH --array=0-63
#SBATCH --output=/scratch/hamza97/meg-deep-validation/logs/dv-cloop_%A_%a.out
#SBATCH --error=/scratch/hamza97/meg-deep-validation/logs/dv-cloop_%A_%a.err

OUT_DIR="${OUT_DIR:-/scratch/hamza97/meg-deep-validation}"
source "${REPO:-/home/hamza97/meg-tokens}/scripts/_slurm_common.sh"
BAND="${BAND:-beta}"
TIER="${TIER:-tier1d}"
decode_task_id

/usr/bin/time -v "$PY" -m meg_tokens.cli.main --config "$CFG" meg deep-validation closed-loop \
  --subject "$SUB" --stream "$STREAM" --band "$BAND" --tier "$TIER" \
  --cp4-dir "$CP4_DIR" --out-dir "$OUT_DIR"
