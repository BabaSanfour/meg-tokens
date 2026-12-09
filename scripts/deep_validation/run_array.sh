#!/bin/bash
# Deep-validation array (MODE=closed-loop or buried-cortex; subjects x streams).
# Recommended submit (records EXPECTED_COMMIT, checks clean tree, derives --array):
#   MODE=buried-cortex BAND=beta bash scripts/_slurm_common.sh scripts/deep_validation/run_array.sh
# File-count inventory:
#   bash scripts/_slurm_common.sh --inventory /scratch/hamza97/meg-deep-validation beta
# ARRAY_SUBJECT_SCOPE=all
# ARRAY_DEFAULT_BANDS=none

#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --job-name=dv-array
#SBATCH --cpus-per-task=4
#SBATCH --mem=16000M
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/hamza97/meg-deep-validation/logs/dv-array_%A_%a.out
#SBATCH --error=/scratch/hamza97/meg-deep-validation/logs/dv-array_%A_%a.err

OUT_DIR="${OUT_DIR:-/scratch/hamza97/meg-deep-validation}"
source "${REPO:-/home/hamza97/meg-tokens}/scripts/_slurm_common.sh"
init_slurm_env
MODE="${MODE:-closed-loop}"
BAND="${BAND:-beta}"
decode_task_id

run_dv "$MODE" \
  --subject "$SUB" --stream "$STREAM" --band "$BAND" \
  --osc-dir "$OSC_DIR" --out-dir "$OUT_DIR"
