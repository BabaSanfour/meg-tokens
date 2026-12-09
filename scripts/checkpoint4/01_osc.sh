#!/bin/bash
# Oscillatory null blocks + 76 deep-dipole injections (32 subjects x 2 streams x BANDS).
# Default BANDS="beta alpha" (0-127). For 3 bands: BANDS="theta gamma highgamma" --array=0-191.
# Submit via: bash scripts/_slurm_common.sh scripts/checkpoint4/01_osc.sh [sbatch args...]

#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --job-name=cp4-osc
#SBATCH --cpus-per-task=4
#SBATCH --mem=16000M
#SBATCH --time=02:00:00
#SBATCH --array=0-127
#SBATCH --output=/scratch/hamza97/meg-checkpoint4/logs/cp4-osc_%A_%a.out
#SBATCH --error=/scratch/hamza97/meg-checkpoint4/logs/cp4-osc_%A_%a.err

source "${REPO:-/home/hamza97/meg-tokens}/scripts/_slurm_common.sh"
init_slurm_env
BANDS="${BANDS:-beta alpha}"
decode_task_id "$BANDS"

run_dv osc --subject "$SUB" --stream "$STREAM" --band "$BAND" --out-dir "$OUT_DIR"
