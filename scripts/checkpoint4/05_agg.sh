#!/bin/bash
# Checkpoint 4 job A5: Cohort aggregation, frozen decision-rule evaluation, tables, and figures.
#
#   mkdir -p /scratch/hamza97/meg-checkpoint4/logs
#   sbatch scripts/checkpoint4/05_agg.sh

#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --job-name=cp4-agg
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/hamza97/meg-checkpoint4/logs/cp4-agg_%j.out
#SBATCH --error=/scratch/hamza97/meg-checkpoint4/logs/cp4-agg_%j.err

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
PROJ_COPY="${PROJ_COPY:-/project/rrg-kjerbi/hamza97/meg-tokens/checkpoint4}"
mkdir -p "$OUT_DIR/logs"

echo "[$(date -Is)] cp4-agg commit=$(git -C "$REPO" rev-parse --short HEAD)"
/usr/bin/time -v "$PY" -m meg_tokens.cli.main --config "$CFG" meg deep-validation aggregate \
  --in-dir "$OUT_DIR" --out-dir "$OUT_DIR" --project-copy-dir "$PROJ_COPY"
echo "[$(date -Is)] DONE cp4-agg"
