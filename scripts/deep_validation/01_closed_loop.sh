#!/bin/bash
# Closed-loop validation array (10 injections, beta, 32 subjects x 2 streams = 64 tasks).

#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --job-name=dv-cloop
#SBATCH --cpus-per-task=4
#SBATCH --mem=16000M
#SBATCH --time=02:00:00
#SBATCH --array=0-63
#SBATCH --output=/scratch/hamza97/meg-deep-validation/logs/dv-cloop_%A_%a.out
#SBATCH --error=/scratch/hamza97/meg-deep-validation/logs/dv-cloop_%A_%a.err

OUT_DIR="${OUT_DIR:-/scratch/hamza97/meg-deep-validation}"
source "${REPO:-/home/hamza97/meg-tokens}/scripts/_slurm_common.sh"
BAND="${BAND:-beta}"
decode_task_id

run_dv closed-loop --subject "$SUB" --stream "$STREAM" --band "$BAND" --cp4-dir "$CP4_DIR" --out-dir "$OUT_DIR"
