#!/bin/bash
# Cohort aggregation, decision-rule evaluation, tables, and figures.
# Submit via: bash scripts/_slurm_common.sh scripts/osc/04_agg.sh [sbatch args...]

#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --job-name=osc-agg
#SBATCH --cpus-per-task=4
#SBATCH --mem=16000M
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/hamza97/meg-osc/logs/osc-agg_%j.out
#SBATCH --error=/scratch/hamza97/meg-osc/logs/osc-agg_%j.err

source "${REPO:-/home/hamza97/meg-tokens}/scripts/_slurm_common.sh"
init_slurm_env

run_dv aggregate --out-dir "$OUT_DIR"
