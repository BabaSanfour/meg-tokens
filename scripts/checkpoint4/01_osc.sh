#!/bin/bash
# Checkpoint 4 array A1: Part (a) 5-block cortex-only null + Part (b) 76 injected cells
# (sLORETA and band LCMV) across 32 subjects x 2 streams x 2 bands = 128 tasks.
# Task 0 is (H01, dss, beta) for canary verification.
#
#   mkdir -p /scratch/hamza97/meg-checkpoint4/logs
#   sbatch --array=0 scripts/checkpoint4/01_osc.sh        # canary: H01 dss beta
#   sbatch --array=1-127 scripts/checkpoint4/01_osc.sh    # remainder

#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --job-name=cp4-osc
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --array=0-127
#SBATCH --output=/scratch/hamza97/meg-checkpoint4/logs/cp4-osc_%A_%a.out
#SBATCH --error=/scratch/hamza97/meg-checkpoint4/logs/cp4-osc_%A_%a.err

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
BANDS=(beta alpha)

SUB_IDX=$((SLURM_ARRAY_TASK_ID / 4))
REM=$((SLURM_ARRAY_TASK_ID % 4))
STR_IDX=$((REM / 2))
BAND_IDX=$((REM % 2))

SUB="${SUBJECTS[$SUB_IDX]}"
STREAM="${STREAMS[$STR_IDX]}"
BAND="${BANDS[$BAND_IDX]}"

echo "[$(date -Is)] cp4-osc task=${SLURM_ARRAY_TASK_ID} subject=${SUB} stream=${STREAM} band=${BAND} commit=$(git -C "$REPO" rev-parse --short HEAD)"
/usr/bin/time -v "$PY" -m meg_tokens.cli.main --config "$CFG" meg deep-validation osc \
  --subject "$SUB" --stream "$STREAM" --band "$BAND" --out-dir "$OUT_DIR"
echo "[$(date -Is)] DONE cp4-osc ${SUB} ${STREAM} ${BAND}"
