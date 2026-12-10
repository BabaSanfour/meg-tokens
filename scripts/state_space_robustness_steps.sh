#!/bin/bash
# Submit Steps 1-3 for the 5 robustness cells into state_space_analysis/robustness/<cell>/steps/.
# Refuses to start unless BIDS/derivatives/state_space/ is populated and git matches clean commit.
# Usage: EXPECTED_COMMIT=<meg-sha> COCO_PIPE_EXPECTED_COMMIT=<coco-sha> \
#   bash scripts/state_space_robustness_steps.sh [--dry-run]

set -eEuo pipefail
die() {
    echo "ERROR: $1" >&2
    shift
    [ "$#" -eq 0 ] || printf '  %s\n' "$@" >&2
    exit 1
}
DRY_RUN=0
for arg in ${@+"$@"}; do
    case "${arg}" in
        --dry-run)
            DRY_RUN=1
            ;;
        -h|--help)
            echo "Usage: EXPECTED_COMMIT=<sha> COCO_PIPE_EXPECTED_COMMIT=<sha> bash $0 [--dry-run]"
            exit 0
            ;;
        *)
            echo "ERROR: unknown argument: ${arg}" >&2
            exit 2
            ;;
    esac
done
REPO="${MEG_TOKENS_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
VENV="${MEG_TOKENS_VENV:-${REPO}/.venv}"
BIDS_ROOT="${BIDS_ROOT:-/scratch/hamza97/meg-tokens/BIDS}"
S="${STATE_SPACE_ROOT:-${BIDS_ROOT}/derivatives/state_space}"
R="${ANALYSIS_ROOT:-${BIDS_ROOT}/derivatives/state_space_analysis}/robustness"
for path_var in BIDS_ROOT S R; do
    [[ "${!path_var}" == /* ]] || die "${path_var} must be an absolute path, got: ${!path_var}"
done
STEP1_MEM="${STEP1_MEM:-16G}"
# The PR #4 check run peaked at 95.99 GiB in Step 2 (DSS x sLORETA); LCMV and induced need more.
STEP2_MEM="${STEP2_MEM:-128G}"
STEP3_MEM="${STEP3_MEM:-64G}"
EXPECTED_COMMIT="${EXPECTED_COMMIT:?set EXPECTED_COMMIT to the 40-char meg-tokens commit hash}"
COCO_PIPE_EXPECTED_COMMIT="${COCO_PIPE_EXPECTED_COMMIT:?set COCO_PIPE_EXPECTED_COMMIT hash}"
for var in EXPECTED_COMMIT COCO_PIPE_EXPECTED_COMMIT; do
    [[ "${!var}" =~ ^[0-9a-f]{40}$ ]] || die "${var} must be 40-char hex, got: ${!var}"
done
for req in "${VENV}/bin/python" "${VENV}/bin/meg-tokens" "${REPO}/scripts/state_space.sh"; do
    [ -e "${req}" ] || die "required path missing: ${req}"
done

# Guard 1: refuse to start unless BIDS/derivatives/state_space/ is completely filled.
SUMMARY_TSVS=("${S}/trial_tables/summary.tsv" "${S}/pca/summary.tsv" "${S}/geometry/summary.tsv")
REQUIRED=("${SUMMARY_TSVS[@]}" "${S}/pca/run_baselines.h5")
for b in theta alpha beta gamma highgamma; do
    REQUIRED+=("${S}/pca/band-${b}_pca.h5" "${S}/pca/band-${b}_replication.h5")
    REQUIRED+=("${S}/geometry/band-${b}_geometry.h5")
done
MISSING=()
for f in "${REQUIRED[@]}"; do
    [ -s "${f}" ] || MISSING+=("${f}")
done
[ "${#MISSING[@]}" -eq 0 ] || die "state_space root is not filled: ${S}" "${MISSING[@]}"
for f in "${SUMMARY_TSVS[@]}"; do
    [ "$(wc -l < "${f}")" -ge 2 ] || die "summary TSV has no data rows: ${f}"
done
shopt -s nullglob
ENTER_TSVS=("${S}/trial_tables"/sub-*_lock-enter_trials.tsv)
shopt -u nullglob
[ "${#ENTER_TSVS[@]}" -gt 0 ] || die "no sub-*_lock-enter_trials.tsv under ${S}/trial_tables"
# Guard 2: refuse to overwrite any existing robustness cell steps/ directory.
CELLS=(ica_sloreta dss_lcmv ica_lcmv dss_induced dss_sloreta_log10)
EXISTING=()
for cell in "${CELLS[@]}"; do
    [ ! -e "${R}/${cell}/steps" ] || EXISTING+=("${R}/${cell}/steps")
done
[ "${#EXISTING[@]}" -eq 0 ] || die "robustness steps already exist:" "${EXISTING[@]}"
# Guard 3: pre-submission provenance verification (clean tree + exact commits).
"${VENV}/bin/python" -B -P - "${EXPECTED_COMMIT}" "${COCO_PIPE_EXPECTED_COMMIT}" <<'PY'
import re
import sys

from meg_tokens.io.provenance import STATE_SPACE_PACKAGES, runtime_provenance

prov = runtime_provenance(packages=STATE_SPACE_PACKAGES)
if prov["git_commit"] != sys.argv[1]:
    raise SystemExit(f"ERROR: git_commit={prov['git_commit']!r} != {sys.argv[1]!r}")
if prov.get("git_dirty") is not False:
    raise SystemExit(f"ERROR: expected clean git tree, got git_dirty={prov.get('git_dirty')!r}")
coco = str(prov["versions"].get("coco-pipe"))
m = re.search(r"\(git ([0-9a-f]{40})\)", coco)
if not m or m.group(1) != sys.argv[2]:
    raise SystemExit(f"ERROR: coco-pipe version mismatch: {coco!r} (expected {sys.argv[2]})")
print(f"PROVENANCE_OK: commit={prov['git_commit']} dirty=False coco-pipe={coco}")
PY

ENV_EXPORTS="ALL,MEG_TOKENS_VENV=${VENV},EXPECTED_COMMIT=${EXPECTED_COMMIT}"
ENV_EXPORTS="${ENV_EXPORTS},COCO_PIPE_EXPECTED_COMMIT=${COCO_PIPE_EXPECTED_COMMIT}"
SUBMITTED_JOBS=()
SUMMARY_LINES=()
cleanup_on_err() {
    local rc=$?
    [ "${BASH_SUBSHELL:-0}" -eq 0 ] || return "${rc}"
    trap - ERR
    if [ "${DRY_RUN}" -eq 0 ] && [ "${#SUBMITTED_JOBS[@]}" -gt 0 ]; then
        echo "ERROR: submission failed (exit ${rc}); cancelling: ${SUBMITTED_JOBS[*]}" >&2
        scancel "${SUBMITTED_JOBS[@]}" || true
    fi
    return "${rc}"
}
trap cleanup_on_err ERR
run_or_dry() {
    if [ "${DRY_RUN}" -eq 1 ]; then
        printf '[dry-run]'
        printf ' %q' "$@"
        printf '\n'
        return 0
    fi
    "$@"
}
submit_step() {
    local cell="$1" tag="$2" step="$3" mem="$4" dep="${5:-}"
    local cmd=(
        sbatch --parsable "--job-name=ss-${cell}-${tag}" "--cpus-per-task=${SLURM_CPUS:-6}"
        "--account=${SLURM_ACCOUNT:-rrg-kjerbi_cpu}" "--mem=${mem}" "--time=${STEP_TIME:-02:00:00}"
        "--output=${R}/logs/${cell}-${tag}-${step}-%j.out" "--export=${ENV_EXPORTS}"
    )
    [ -z "${dep}" ] || cmd+=(--kill-on-invalid-dep=yes "--dependency=afterok:${dep}")
    cmd+=("${REPO}/scripts/state_space.sh" "${R}/${cell}/steps_config.toml" "${step}")
    if [ "${DRY_RUN}" -eq 1 ]; then
        LAST_JID="<${cell}_${tag}>"
        printf '[dry-run] %s=' "${LAST_JID}"
        printf '%q ' "${cmd[@]}"
        printf '\n'
        return 0
    fi
    LAST_JID="$("${cmd[@]}")"
    SUBMITTED_JOBS+=("${LAST_JID}")
}
submit_cell() {
    local cell="$1" stream="$2" src_method="$3" measure="$4" tables_src="${5:-}" dep="${6:-}"
    local dir="${R}/${cell}" toml s2="" prefix="" dep_note="" entry=""
    printf -v toml '[paths]\nbids_root = "%s"\nbehavior_root = "%s"\noutput_root = "%s"\n\n' \
        "${BIDS_ROOT}" "${BIDS_ROOT}" "${dir}/steps"
    printf -v toml '%s[data]\nstream = "%s"\nsource_method = "%s"\n\n[pca]\nmeasure = "%s"\n' \
        "${toml}" "${stream}" "${src_method}" "${measure}"
    if [ "${DRY_RUN}" -eq 1 ]; then
        printf '[dry-run] write %s/steps_config.toml:\n%s' "${dir}" "${toml}" | sed '2,$s/^/  /'
    else
        mkdir -p "${dir}/steps"
        printf '%s' "${toml}" > "${dir}/steps_config.toml"
    fi
    if [ -z "${tables_src}" ]; then
        submit_step "${cell}" step1 trial-tables "${STEP1_MEM}"
        ICA_S1="${LAST_JID}"
        dep="${ICA_S1}"
        prefix="step1=${ICA_S1} (${STEP1_MEM}) -> "
    else
        run_or_dry ln -s "${tables_src}" "${dir}/steps/trial_tables"
        dep_note="${dep:+, afterok:${dep}}"
    fi
    submit_step "${cell}" step2 pca "${STEP2_MEM}" "${dep}"
    s2="${LAST_JID}"
    submit_step "${cell}" step3 geometry "${STEP3_MEM}" "${s2}"
    printf -v entry '  %-18s %sstep2=%s (%s%s) -> step3=%s (%s)' \
        "${cell}:" "${prefix}" "${s2}" "${STEP2_MEM}" "${dep_note}" "${LAST_JID}" "${STEP3_MEM}"
    SUMMARY_LINES+=("${entry}")
}

run_or_dry mkdir -p "${R}/logs"
submit_cell ica_sloreta       ica sloreta db_run ""
submit_cell dss_lcmv          dss lcmv    db_run "${S}/trial_tables"
submit_cell ica_lcmv          ica lcmv    db_run "${R}/ica_sloreta/steps/trial_tables" "${ICA_S1}"
submit_cell dss_induced       dss induced db_run "${S}/trial_tables"
submit_cell dss_sloreta_log10 dss sloreta log10  "${S}/trial_tables"
trap - ERR
if [ "${DRY_RUN}" -eq 1 ]; then
    echo "DRY_RUN_COMPLETE: 11 jobs planned across 5 robustness cells (0 submitted)."
    exit 0
fi
IFS=,
echo "SUBMITTED (${#SUBMITTED_JOBS[@]} jobs across ${#CELLS[@]} robustness cells):"
printf '%s\n' "${SUMMARY_LINES[@]}"
printf '\nMonitor:\n  sacct -j %s --format=JobID,JobName%%26,State,Elapsed,MaxRSS,ReqMem\n' \
    "${SUBMITTED_JOBS[*]}"
