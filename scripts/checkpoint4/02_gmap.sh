#!/bin/bash
# Gamma-MAP on averaged button-press evoked windows (32 subjects x 2 streams = 64 tasks).
# Submit via: bash scripts/_slurm_common.sh scripts/checkpoint4/02_gmap.sh [sbatch args...]

#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --job-name=cp4-gmap
#SBATCH --cpus-per-task=4
#SBATCH --mem=16000M
#SBATCH --time=02:00:00
#SBATCH --array=0-63
#SBATCH --output=/scratch/hamza97/meg-checkpoint4/logs/cp4-gmap_%A_%a.out
#SBATCH --error=/scratch/hamza97/meg-checkpoint4/logs/cp4-gmap_%A_%a.err

source "${REPO:-/home/hamza97/meg-tokens}/scripts/_slurm_common.sh"
init_slurm_env
decode_task_id

run_dv gmap --subject "$SUB" --stream "$STREAM" --out-dir "$OUT_DIR"
