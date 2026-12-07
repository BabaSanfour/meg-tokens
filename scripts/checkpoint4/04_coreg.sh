#!/bin/bash
# Checkpoint 4 array A4: Meyer et al. (2017) random fiducial co-registration perturbation
# (SD = 3 mm/axis) on structures passing Criteria 1-4 across 32 subjects x 2 streams x 5 bands = 320 tasks.
# Set STRUCTURES="StructA StructB" to override the default passing_criteria1_to_4*.json union list.
#
#   mkdir -p /scratch/hamza97/meg-checkpoint4/logs
#   sbatch scripts/checkpoint4/04_coreg.sh

#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --job-name=cp4-coreg
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --array=0-319
#SBATCH --output=/scratch/hamza97/meg-checkpoint4/logs/cp4-coreg_%A_%a.out
#SBATCH --error=/scratch/hamza97/meg-checkpoint4/logs/cp4-coreg_%A_%a.err

set -euo pipefail
REPO="${REPO:-/home/hamza97/meg-tokens}"
if [ -z "${EXPECTED_COMMIT:-}" ]; then
  echo "ERROR: EXPECTED_COMMIT must be set to the expected short git commit hash" >&2
  exit 1
fi
ACTUAL=$(git -C "$REPO" rev-parse --short HEAD)
if [ "$ACTUAL" != "$EXPECTED_COMMIT" ]; then
  echo "ERROR: expected commit $EXPECTED_COMMIT, found $ACTUAL" >&2
  exit 1
fi
if [ -n "$(git -C "$REPO" status --porcelain)" ]; then
  echo "ERROR: dirty working tree in $REPO" >&2
  exit 1
fi
export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
PY="${PY:-/home/hamza97/meg-tokens/.venv/bin/python}"
CFG="${CFG:-/home/hamza97/meg-tokens/tokens.toml}"
OUT_DIR="${OUT_DIR:-/scratch/hamza97/meg-checkpoint4}"
mkdir -p "$OUT_DIR/logs"

SUBJECTS=(
  H01 H02 H03 H04 H05 H06 H07 H08
  H09 H10 H11 H12 H13 H14 H15 H16
  H17 H18 H19 H20 H21 H22 H23 H24
  H25 H26 H27 H28 H29 H30 H31 H32
)
STREAMS=(dss ica)
BANDS=(theta alpha beta gamma highgamma)

SUB_IDX=$((SLURM_ARRAY_TASK_ID / 10))
REM=$((SLURM_ARRAY_TASK_ID % 10))
STR_IDX=$((REM / 5))
BAND_IDX=$((REM % 5))

SUB="${SUBJECTS[$SUB_IDX]}"
STREAM="${STREAMS[$STR_IDX]}"
BAND="${BANDS[$BAND_IDX]}"

EXTRA_ARGS=()
if [ -n "${STRUCTURES:-}" ]; then
  IFS=' ,' read -r -a STRUCT_ARR <<< "$STRUCTURES"
  EXTRA_ARGS+=(--structures "${STRUCT_ARR[@]}")
fi

echo "[$(date -Is)] cp4-coreg task=${SLURM_ARRAY_TASK_ID} subject=${SUB} stream=${STREAM} band=${BAND} commit=$(git -C "$REPO" rev-parse --short HEAD)"
/usr/bin/time -v "$PY" -m meg_tokens.cli.main --config "$CFG" meg deep-validation coreg \
  --subject "$SUB" --stream "$STREAM" --band "$BAND" --out-dir "$OUT_DIR" \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
echo "[$(date -Is)] DONE cp4-coreg ${SUB} ${STREAM} ${BAND}"
