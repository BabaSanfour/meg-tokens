#!/bin/bash
# State-space tables (commitment as estimated, then 0.1 s later) and figures, from the repository
# checkout the job is submitted from (never on a login node):
#   sbatch scripts/state_space_analysis.sh <config.toml> [all|figures] [cell ...]
# Each cell's provenance file records the commit, whether the tree was clean, and the versions.
#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --job-name=state-space-analysis
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/state-space-analysis-%j.out

set -euo pipefail
CONFIG="${1:?usage: sbatch scripts/state_space_analysis.sh <config.toml> [all|figures] [cell ...]}"
STAGE="${2:-all}"
CELLS=()
[ "$#" -le 2 ] || CELLS=(--cell "${@:3}")
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
VENV="${MEG_TOKENS_VENV:-${REPO}/.venv}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg
echo "started=$(date -Iseconds) job=${SLURM_JOB_ID:-local} config=${CONFIG} stage=${STAGE}"
if [ "$STAGE" = "all" ]; then
    for shift_s in 0 0.1; do
        "${VENV}/bin/meg-tokens" --config "$CONFIG" state-space analyze \
            --n-jobs "${SLURM_CPUS_PER_TASK:-1}" --shift-s "$shift_s" ${CELLS[@]+"${CELLS[@]}"}
    done
elif [ "$STAGE" != "figures" ]; then
    echo "Unknown stage: $STAGE" >&2
    exit 2
fi
"${VENV}/bin/python" "${REPO}/scripts/figures/state_space.py" --config "$CONFIG" \
    ${CELLS[@]+"${CELLS[@]}"}
echo "finished=$(date -Iseconds)"
