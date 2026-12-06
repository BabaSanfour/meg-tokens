#!/bin/bash
# The cohort's cleaning checks and the report's MEG figures (meg.md, Checks).
# One job, after every task of scripts/checks_array.sh. Never run this command
# directly on a login node.
#
#   mkdir -p logs
#   sbatch scripts/checks.sh tokens.toml

#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --job-name=checks-group
#SBATCH --partition=cpubase_bycore_b1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4000M
#SBATCH --time=00:30:00
#SBATCH --output=logs/checks-group-%j.out

set -euo pipefail

CONFIG="${1:?usage: sbatch scripts/checks.sh <config.toml>}"
echo "started=$(date --iso-8601=seconds) job=${SLURM_JOB_ID} host=$(hostname)"
echo "commit=$(git rev-parse HEAD) dirty=$(git status --porcelain | tr '\n' ';')"
/usr/bin/time -v ./.venv/bin/meg-tokens --config "$CONFIG" analyze checks
/usr/bin/time -v ./.venv/bin/meg-tokens --config "$CONFIG" report checks
echo "finished=$(date --iso-8601=seconds)"
