#!/bin/bash
# Extract per-trial EOG (VEOG/HEOG) and occipital-rim muscle sentinels (100 Hz)
# for all 32 participants x 2 streams (DSS, ICA) into state_space/sentinels/,
# verify the 64 output files, and lock the output folder read-only.
#
# /nearline is not mounted on fir compute nodes; archive the locked folder
# afterwards from a login node inside tmux using:
#   scripts/archive_state_space_sentinels.sh
#
# Usage:
#   EXPECTED_COMMIT=<meg-sha> sbatch scripts/extract_state_space_sentinels.sh

#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --job-name=ss-sentinels
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=/project/rrg-kjerbi/hamza97/meg-tokens/archive/state_space_sentinels_slurm-%j.out

set -euo pipefail

REPO="${MEG_TOKENS_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
VENV="${MEG_TOKENS_VENV:-${REPO}/.venv}"
BIDS_ROOT="${BIDS_ROOT:-/scratch/hamza97/meg-tokens/BIDS}"
STATE_SPACE_ROOT="${STATE_SPACE_ROOT:-${BIDS_ROOT}/derivatives/state_space}"
CONFIG="${CONFIG:-${STATE_SPACE_ROOT}/config.toml}"
SENTINELS_DIR="${STATE_SPACE_ROOT}/sentinels"
ARCHIVE_DIR="${ARCHIVE_DIR:-/project/rrg-kjerbi/hamza97/meg-tokens/archive}"
DATE_STAMP="${DATE_STAMP:-$(date -u +%Y-%m-%d)}"
LOG_FILE="${ARCHIVE_DIR}/state_space_sentinels_extract_${DATE_STAMP}.log"
EXPECTED_FILES=64

: "${EXPECTED_COMMIT:?set EXPECTED_COMMIT to the reviewed meg-tokens commit}"

mkdir -p "${ARCHIVE_DIR}"
exec > >(tee -a "${LOG_FILE}") 2>&1

log() {
    printf '%s\n' "$*"
}

log "=== START state_space_sentinels extract host=$(hostname) utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) ==="

# 1. Preflight checks: config, state_space root, clean target, commit match.
log "=== PREFLIGHT CHECKS ==="
test -f "${CONFIG}" || { log "ERROR: missing config ${CONFIG}"; exit 1; }
test -d "${STATE_SPACE_ROOT}" || { log "ERROR: missing ${STATE_SPACE_ROOT}"; exit 1; }

if [ -e "${SENTINELS_DIR}" ]; then
    log "ERROR: target already exists: ${SENTINELS_DIR}"
    exit 1
fi

"${VENV}/bin/python" - "${EXPECTED_COMMIT}" <<'PY'
import sys
from meg_tokens.io import runtime_provenance

expected = sys.argv[1]
prov = runtime_provenance(packages=("mne", "coco_pipe"))
commit, dirty = prov.get("git_commit", ""), prov.get("git_dirty", True)
if not commit.startswith(expected) or dirty:
    raise SystemExit(f"ERROR: repo commit={commit!r} dirty={dirty!r}, expected clean {expected!r}")
print(f"Verified meg-tokens commit={commit} dirty={dirty}")
PY

# Temporarily allow creating state_space/sentinels/ if state_space is locked read-only.
RESTORE_RO=0
if [ ! -w "${STATE_SPACE_ROOT}" ]; then
    chmod u+w "${STATE_SPACE_ROOT}"
    RESTORE_RO=1
fi
cleanup() {
    local rc=$?
    if [ "${RESTORE_RO}" -eq 1 ]; then
        chmod a-w "${STATE_SPACE_ROOT}" || true
    fi
    if [ "${rc}" -ne 0 ]; then
        log "=== ABORTED exit=${rc} host=$(hostname) utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
    fi
}
trap cleanup EXIT

# 2. Extract sentinels for all 32 subjects x 2 streams (DSS and ICA).
log "=== Step 1: Extracting sentinels into ${SENTINELS_DIR} ==="
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
/usr/bin/time -v "${VENV}/bin/meg-tokens" \
    --config "${CONFIG}" state-space sentinels \
    --streams dss ica \
    --n-jobs "${SLURM_CPUS_PER_TASK:-16}"

# 3. Verify file count and lock read-only.
log "=== Step 2: Verify sentinel files and lock read-only ==="
n_h5="$(find "${SENTINELS_DIR}" -maxdepth 1 -type f -name '*_sentinels.h5' | wc -l)"
n_dss="$(find "${SENTINELS_DIR}" -maxdepth 1 -type f -name '*_proc-dss_sentinels.h5' | wc -l)"
n_ica="$(find "${SENTINELS_DIR}" -maxdepth 1 -type f -name '*_proc-ica_sentinels.h5' | wc -l)"
if [ "${n_h5}" -ne "${EXPECTED_FILES}" ] || [ "${n_dss}" -ne 32 ] || [ "${n_ica}" -ne 32 ]; then
    log "ERROR: expected ${EXPECTED_FILES} sentinel files (32 dss, 32 ica), found ${n_h5} (${n_dss} dss, ${n_ica} ica)"
    exit 1
fi
chmod -R a-w "${SENTINELS_DIR}"
src_size="$(du -sh "${SENTINELS_DIR}" | cut -f1)"
src_entries="$(find "${SENTINELS_DIR}" | wc -l)"
src_non_dir="$(find "${SENTINELS_DIR}" -type f | wc -l)"
log "Locked ${SENTINELS_DIR}: size=${src_size}, entries=${src_entries}, files=${src_non_dir} (dss=${n_dss}, ica=${n_ica})"
log "Next step (on a fir login node in tmux): EXPECTED_COMMIT=${EXPECTED_COMMIT} bash scripts/archive_state_space_sentinels.sh"
log "=== DONE exit=0 host=$(hostname) utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
