#!/bin/bash
# Omitted-structure and nearest-cortex controls (CTRL_SUBJECTS x streams x BANDS).
# Default: all bands from meg_tokens.meg.band_power.BANDS.
# Subset example: BANDS="beta alpha" bash scripts/_slurm_common.sh scripts/osc/03_ctrl.sh
# Submit via: bash scripts/_slurm_common.sh scripts/osc/03_ctrl.sh [sbatch args...]
# ARRAY_SUBJECT_SCOPE=ctrl
# ARRAY_DEFAULT_BANDS=all

#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --job-name=osc-ctrl
#SBATCH --cpus-per-task=4
#SBATCH --mem=16000M
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/hamza97/meg-osc/logs/osc-ctrl_%A_%a.out
#SBATCH --error=/scratch/hamza97/meg-osc/logs/osc-ctrl_%A_%a.err

source "${REPO:-/home/hamza97/meg-tokens}/scripts/_slurm_common.sh"
init_slurm_env
SUBJECT_SCOPE=ctrl
if [ -z "${BANDS:-}" ]; then
  BANDS="$("$PY" -c "from meg_tokens.meg.band_power import BANDS; print(' '.join(BANDS))")"
fi
decode_task_id "$BANDS"

run_dv ctrl --subject "$SUB" --stream "$STREAM" --band "$BAND" --out-dir "$OUT_DIR"
