#!/bin/bash
# Oscillatory null blocks and 76 deep-dipole injections (subjects x streams x BANDS).
# Default BANDS="beta alpha". Override with BANDS="theta gamma highgamma".
# Submit via: bash scripts/_slurm_common.sh scripts/osc/01_osc.sh [sbatch args...]
# ARRAY_SUBJECT_SCOPE=all
# ARRAY_DEFAULT_BANDS=beta alpha

#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --job-name=osc-sim
#SBATCH --cpus-per-task=4
#SBATCH --mem=16000M
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/hamza97/meg-osc/logs/osc-sim_%A_%a.out
#SBATCH --error=/scratch/hamza97/meg-osc/logs/osc-sim_%A_%a.err

source "${REPO:-/home/hamza97/meg-tokens}/scripts/_slurm_common.sh"
init_slurm_env
BANDS="${BANDS:-beta alpha}"
decode_task_id "$BANDS"

run_dv osc --subject "$SUB" --stream "$STREAM" --band "$BAND" --out-dir "$OUT_DIR"
