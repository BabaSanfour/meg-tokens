#!/bin/bash
# Oscillatory null blocks + 76 deep-dipole injections (32 subjects x 2 streams x BANDS).
# Default BANDS="beta alpha" (0-127). For 3 bands: BANDS="theta gamma highgamma" --array=0-191.

#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --job-name=cp4-osc
#SBATCH --cpus-per-task=4
#SBATCH --mem=16000M
#SBATCH --time=02:00:00
#SBATCH --array=0-127
#SBATCH --output=/scratch/hamza97/meg-checkpoint4/logs/cp4-osc_%A_%a.out
#SBATCH --error=/scratch/hamza97/meg-checkpoint4/logs/cp4-osc_%A_%a.err

source "${REPO:-/home/hamza97/meg-tokens}/scripts/_slurm_common.sh"
BANDS="${BANDS:-beta alpha}"
decode_task_id "$BANDS"

echo "[$(date -Is)] cp4-osc task=${SLURM_ARRAY_TASK_ID} subject=${SUB} stream=${STREAM} band=${BAND} commit=${COMMIT_SHORT}"
/usr/bin/time -v "$PY" -m meg_tokens.cli.main --config "$CFG" meg deep-validation osc \
  --subject "$SUB" --stream "$STREAM" --band "$BAND" --out-dir "$OUT_DIR"
echo "[$(date -Is)] DONE cp4-osc ${SUB} ${STREAM} ${BAND}"
