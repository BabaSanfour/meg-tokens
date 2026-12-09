#!/bin/bash
# Cohort band choice from spectral peaks (specparam group report and band-edge
# figure) for both streams. Computes any missing sensor spectra on demand via
# `report band-choice`. Never run this command directly on a login node.
#
#   mkdir -p logs
#   sbatch scripts/band_choice.sh tokens.toml               # fixed aperiodic (default)
#   sbatch scripts/band_choice.sh tokens.toml --aperiodic knee
#
# Sized for computing missing sensor spectra across all 32 subjects x 2 streams
# (~30-60 min, ~2-4 GB peak loading one run at a time). With precomputed
# `*_psd.h5` spectra already on disk, both streams finish in ~3 min (~0.3 GB).

#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --job-name=band-choice
#SBATCH --partition=cpubase_bycore_b1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4000M
#SBATCH --time=02:00:00
#SBATCH --output=logs/band-choice-%j.out

set -euo pipefail

CONFIG="${1:?usage: sbatch scripts/band_choice.sh <config.toml> [--aperiodic knee]}"
EXTRA=("${@:2}")

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

echo "started=$(date --iso-8601=seconds) job=${SLURM_JOB_ID:-local} host=$(hostname)"
echo "commit=$(git rev-parse HEAD) dirty=$(git status --porcelain | tr '\n' ';')"
/usr/bin/time -v ./.venv/bin/meg-tokens --config "$CONFIG" report band-choice "${EXTRA[@]}"
echo "finished=$(date --iso-8601=seconds)"
