#!/bin/bash
# Array A2: Gamma-MAP on averaged button-press evoked windows (32 subjects x 2 streams = 64 tasks).

#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --job-name=cp4-gmap
#SBATCH --cpus-per-task=4
#SBATCH --mem=16000M
#SBATCH --time=02:00:00
#SBATCH --array=0-63
#SBATCH --output=/scratch/hamza97/meg-checkpoint4/logs/cp4-gmap_%A_%a.out
#SBATCH --error=/scratch/hamza97/meg-checkpoint4/logs/cp4-gmap_%A_%a.err

source "${REPO:-/home/hamza97/meg-tokens}/scripts/_slurm_common.sh"
decode_task_id

echo "[$(date -Is)] cp4-gmap task=${SLURM_ARRAY_TASK_ID} subject=${SUB} stream=${STREAM} commit=${COMMIT_SHORT}"
/usr/bin/time -v "$PY" -m meg_tokens.cli.main --config "$CFG" meg deep-validation gmap \
  --subject "$SUB" --stream "$STREAM" --out-dir "$OUT_DIR"
echo "[$(date -Is)] DONE cp4-gmap ${SUB} ${STREAM}"
