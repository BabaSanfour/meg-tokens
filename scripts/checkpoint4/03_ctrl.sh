#!/bin/bash
# Array A3: omitted-structure and nearest-cortex controls (4 subjects x 2 streams x BANDS).
# Default BANDS="beta alpha" (0-15). For 3 bands: BANDS="theta gamma highgamma" --array=0-23.

#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --job-name=cp4-ctrl
#SBATCH --cpus-per-task=4
#SBATCH --mem=16000M
#SBATCH --time=00:30:00
#SBATCH --array=0-15
#SBATCH --output=/scratch/hamza97/meg-checkpoint4/logs/cp4-ctrl_%A_%a.out
#SBATCH --error=/scratch/hamza97/meg-checkpoint4/logs/cp4-ctrl_%A_%a.err

source "${REPO:-/home/hamza97/meg-tokens}/scripts/_slurm_common.sh"
SUBJECTS=(H01 H04 H13 H26)
BANDS="${BANDS:-beta alpha}"
decode_task_id "$BANDS"

echo "[$(date -Is)] cp4-ctrl task=${SLURM_ARRAY_TASK_ID} subject=${SUB} stream=${STREAM} band=${BAND} commit=${COMMIT_SHORT}"
/usr/bin/time -v "$PY" -m meg_tokens.cli.main --config "$CFG" meg deep-validation ctrl \
  --subject "$SUB" --stream "$STREAM" --band "$BAND" --out-dir "$OUT_DIR"
echo "[$(date -Is)] DONE cp4-ctrl ${SUB} ${STREAM} ${BAND}"
