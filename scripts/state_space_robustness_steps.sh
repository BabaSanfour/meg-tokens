#!/bin/bash
# Submit Steps 1-3 for the 5 robustness cells into state_space_analysis/robustness/<cell>/steps/.
# Refuses to overwrite an existing cell. scripts/state_space.sh checks both commits in every job.
# Usage: EXPECTED_COMMIT=<meg-sha> COCO_PIPE_EXPECTED_COMMIT=<coco-sha> \
#   bash scripts/state_space_robustness_steps.sh

set -euo pipefail
REPO="${MEG_TOKENS_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
VENV="${MEG_TOKENS_VENV:-${REPO}/.venv}"
BIDS_ROOT="${BIDS_ROOT:-/scratch/hamza97/meg-tokens/BIDS}"
S="${STATE_SPACE_ROOT:-${BIDS_ROOT}/derivatives/state_space}"
R="${ANALYSIS_ROOT:-${BIDS_ROOT}/derivatives/state_space_analysis}/robustness"
STEP1_MEM="${STEP1_MEM:-16G}"
# Step 2 uses up to 96 GiB on DSS x sLORETA; LCMV and induced use more.
STEP2_MEM="${STEP2_MEM:-128G}"
STEP3_MEM="${STEP3_MEM:-64G}"
: "${EXPECTED_COMMIT:?set EXPECTED_COMMIT}" "${COCO_PIPE_EXPECTED_COMMIT:?set COCO_PIPE_EXPECTED_COMMIT}"
for cell in ica_sloreta dss_lcmv ica_lcmv dss_induced dss_sloreta_log10; do
    if [ -e "${R}/${cell}/steps" ]; then
        echo "ERROR: robustness steps already exist: ${R}/${cell}/steps" >&2
        exit 1
    fi
done
EXPORTS="ALL,MEG_TOKENS_VENV=${VENV},EXPECTED_COMMIT=${EXPECTED_COMMIT}"
EXPORTS="${EXPORTS},COCO_PIPE_EXPECTED_COMMIT=${COCO_PIPE_EXPECTED_COMMIT}"

submit_step() {  # cell tag step mem [dependency]; prints the job id
    local cmd=(
        sbatch --parsable "--job-name=ss-$1-$2" "--cpus-per-task=${SLURM_CPUS:-6}"
        "--account=rrg-kjerbi_cpu" "--mem=$4" "--time=${STEP_TIME:-02:00:00}"
        "--output=${R}/logs/$1-$2-$3-%j.out" "--export=${EXPORTS}"
    )
    [ -z "${5:-}" ] || cmd+=(--kill-on-invalid-dep=yes "--dependency=afterok:$5")
    "${cmd[@]}" "${REPO}/scripts/state_space.sh" "${R}/$1/steps_config.toml" "$3"
}

submit_cell() {  # cell stream source_method measure [trial_tables_source] [dependency]
    local cell="$1" dir="${R}/$1" dep="${6:-}"
    mkdir -p "${dir}/steps"
    printf '[paths]\nbids_root = "%s"\nbehavior_root = "%s"\noutput_root = "%s"\n\n' \
        "${BIDS_ROOT}" "${BIDS_ROOT}" "${dir}/steps" > "${dir}/steps_config.toml"
    printf '[data]\nstream = "%s"\nsource_method = "%s"\n\n[pca]\nmeasure = "%s"\n' \
        "$2" "$3" "$4" >> "${dir}/steps_config.toml"
    if [ -z "${5:-}" ]; then
        dep="$(submit_step "${cell}" step1 trial-tables "${STEP1_MEM}")"
        LAST_STEP1="${dep}"
    else
        ln -s "$5" "${dir}/steps/trial_tables"
    fi
    local s2
    s2="$(submit_step "${cell}" step2 pca "${STEP2_MEM}" "${dep}")"
    echo "${cell}: step2=${s2} step3=$(submit_step "${cell}" step3 geometry "${STEP3_MEM}" "${s2}")"
}

mkdir -p "${R}/logs"
submit_cell ica_sloreta       ica sloreta db_run ""
ICA_S1="${LAST_STEP1}"
submit_cell dss_lcmv          dss lcmv    db_run "${S}/trial_tables"
submit_cell ica_lcmv          ica lcmv    db_run "${R}/ica_sloreta/steps/trial_tables" "${ICA_S1}"
submit_cell dss_induced       dss induced db_run "${S}/trial_tables"
submit_cell dss_sloreta_log10 dss sloreta log10  "${S}/trial_tables"
