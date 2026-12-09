#!/bin/bash
# Omitted-structure and nearest-cortex controls (4 subjects x 2 streams x BANDS).
# Default: all 5 bands from meg_tokens.meg.band_power.BANDS (40 tasks, --array=0-39).
# Subset example: BANDS="beta alpha" bash scripts/_slurm_common.sh scripts/checkpoint4/03_ctrl.sh --array=0-15
# Submit via: bash scripts/_slurm_common.sh scripts/checkpoint4/03_ctrl.sh [sbatch args...]

#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --job-name=cp4-ctrl
#SBATCH --cpus-per-task=4
#SBATCH --mem=16000M
#SBATCH --time=00:30:00
#SBATCH --array=0-39
#SBATCH --output=/scratch/hamza97/meg-checkpoint4/logs/cp4-ctrl_%A_%a.out
#SBATCH --error=/scratch/hamza97/meg-checkpoint4/logs/cp4-ctrl_%A_%a.err

source "${REPO:-/home/hamza97/meg-tokens}/scripts/_slurm_common.sh"
init_slurm_env
_ctrl_out=$("$PY" -c "from meg_tokens.workflows.deep_validation import CTRL_SUBJECTS; print('\n'.join(CTRL_SUBJECTS))")
while IFS= read -r _s; do if [ -n "$_s" ]; then SUBJECTS+=("$_s"); fi; done <<< "$_ctrl_out"
(( ${#SUBJECTS[@]} > 0 )) || { echo "ERROR: empty CTRL_SUBJECTS" >&2; exit 1; }
if [ -z "${BANDS:-}" ]; then
  BANDS="$("$PY" -c "from meg_tokens.meg.band_power import BANDS; print(' '.join(BANDS))")"
fi
decode_task_id "$BANDS"

run_dv ctrl --subject "$SUB" --stream "$STREAM" --band "$BAND" --out-dir "$OUT_DIR"
