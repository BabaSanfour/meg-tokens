#!/bin/bash
# Job A5: cohort aggregation, decision-rule evaluation, tables, and figures.

#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --job-name=cp4-agg
#SBATCH --cpus-per-task=4
#SBATCH --mem=16000M
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/hamza97/meg-checkpoint4/logs/cp4-agg_%j.out
#SBATCH --error=/scratch/hamza97/meg-checkpoint4/logs/cp4-agg_%j.err

source "${REPO:-/home/hamza97/meg-tokens}/scripts/_slurm_common.sh"

echo "[$(date -Is)] cp4-agg commit=${COMMIT_SHORT}"
/usr/bin/time -v "$PY" -m meg_tokens.cli.main --config "$CFG" meg deep-validation aggregate \
  --in-dir "$OUT_DIR" --out-dir "$OUT_DIR"
echo "[$(date -Is)] DONE cp4-agg"
