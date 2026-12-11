#!/bin/bash
# Extract per-trial EOG (VEOG/HEOG) and occipital-rim muscle sentinels (100 Hz)
# for all 32 participants x 2 streams (DSS, ICA) into state_space/sentinels/,
# lock the output folder read-only, archive it to nearline with .list and
# .sha256, verify member counts and checksum, and record every step in the
# project archive log.
#
# Usage:
#   EXPECTED_COMMIT=<meg-sha> sbatch scripts/extract_state_space_sentinels.sh

#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --job-name=ss-sentinels
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=/project/rrg-kjerbi/hamza97/meg-tokens/archive/state_space_sentinels_slurm-%j.out

set -euo pipefail

REPO="${MEG_TOKENS_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
VENV="${MEG_TOKENS_VENV:-${REPO}/.venv}"
BIDS_ROOT="${BIDS_ROOT:-/scratch/hamza97/meg-tokens/BIDS}"
STATE_SPACE_ROOT="${STATE_SPACE_ROOT:-${BIDS_ROOT}/derivatives/state_space}"
CONFIG="${CONFIG:-${STATE_SPACE_ROOT}/config.toml}"
SENTINELS_DIR="${STATE_SPACE_ROOT}/sentinels"
NEARLINE_DIR="${NEARLINE_DIR:-/nearline/rrg-kjerbi/hamza97/meg-tokens}"
ARCHIVE_DIR="${ARCHIVE_DIR:-/project/rrg-kjerbi/hamza97/meg-tokens/archive}"
DATE_STAMP="${DATE_STAMP:-$(date -u +%Y-%m-%d)}"
LOG_FILE="${ARCHIVE_DIR}/state_space_sentinels_${DATE_STAMP}.log"
MIN_NEARLINE_FREE_GIB=5
MIN_NEARLINE_FREE_FILES=5
EXPECTED_FILES=64

: "${EXPECTED_COMMIT:?set EXPECTED_COMMIT to the reviewed meg-tokens commit}"
SHORT_COMMIT="${EXPECTED_COMMIT:0:7}"
TAR_NAME="meg-tokens_state_space_sentinels_${SHORT_COMMIT}.tar"
TAR_PATH="${NEARLINE_DIR}/${TAR_NAME}"
TAR_PARTIAL="${TAR_PATH}.partial"

mkdir -p "${ARCHIVE_DIR}"
exec > >(tee -a "${LOG_FILE}") 2>&1

log() {
    printf '%s\n' "$*"
}

log "=== START state_space_sentinels host=$(hostname) utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) ==="

# 1. Preflight checks: commit match, clean targets, nearline quota.
log "=== PREFLIGHT CHECKS ==="
test -f "${CONFIG}" || { log "ERROR: missing config ${CONFIG}"; exit 1; }
test -d "${STATE_SPACE_ROOT}" || { log "ERROR: missing ${STATE_SPACE_ROOT}"; exit 1; }
test -d "${NEARLINE_DIR}" || { log "ERROR: missing or unmounted ${NEARLINE_DIR}"; exit 1; }
command -v diskusage_report >/dev/null 2>&1 || { log "ERROR: diskusage_report not found"; exit 1; }

if [ -e "${SENTINELS_DIR}" ]; then
    log "ERROR: target already exists: ${SENTINELS_DIR}"
    exit 1
fi
for suffix in "" ".sha256" ".list" ".partial"; do
    if [ -e "${TAR_PATH}${suffix}" ]; then
        log "ERROR: nearline archive already exists: ${TAR_PATH}${suffix}"
        exit 1
    fi
done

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

log "=== diskusage_report BEFORE ==="
DU_OUT="$(diskusage_report)"
log "${DU_OUT}"

python3 - "${DU_OUT}" "${MIN_NEARLINE_FREE_GIB}" "${MIN_NEARLINE_FREE_FILES}" <<'PY'
import re, sys

report, min_gib, min_files = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
unit_gib = {"B": 1 / 1024**3, "KiB": 1 / 1024**2, "MiB": 1 / 1024, "GiB": 1.0, "TiB": 1024.0}
unit_cnt = {"": 1, "K": 1_000, "M": 1_000_000}

def to_gib(token: str) -> float:
    m = re.fullmatch(r"([0-9.]+)(B|KiB|MiB|GiB|TiB)", token)
    if not m:
        raise ValueError(f"Unrecognized space token: {token}")
    return float(m.group(1)) * unit_gib[m.group(2)]

def to_count(token: str) -> int:
    m = re.fullmatch(r"([0-9.]+)([KM]?)", token)
    if not m:
        raise ValueError(f"Unrecognized file-count token: {token}")
    return int(float(m.group(1)) * unit_cnt[m.group(2)])

line = next((ln for ln in report.splitlines() if "/nearline (project rrg-kjerbi)" in ln), None)
if line is None:
    raise SystemExit("ERROR: '/nearline (project rrg-kjerbi)' row not found in diskusage_report")
m = re.search(
    r"([0-9.]+(?:B|KiB|MiB|GiB|TiB))\s*/\s*([0-9.]+(?:B|KiB|MiB|GiB|TiB))\s+"
    r"([0-9.]+[KM]?)\s*/\s*([0-9.]+[KM]?)",
    line,
)
if not m:
    raise SystemExit(f"ERROR: could not parse nearline quota row: {line}")
free_gib = to_gib(m.group(2)) - to_gib(m.group(1))
free_files = to_count(m.group(4)) - to_count(m.group(3))
print(f"Nearline rrg-kjerbi free: {free_gib:.1f} GiB (need >= {min_gib:.0f}), {free_files} files (need >= {min_files})")
if free_gib < min_gib or free_files < min_files:
    raise SystemExit("ERROR: insufficient nearline space or file quota")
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
log "Locked ${SENTINELS_DIR}: size=${src_size}, files=${src_non_dir} (dss=${n_dss}, ica=${n_ica})"

# 4. Archive to nearline with .list and .sha256 and verify.
log "=== Step 3: Archive ${SENTINELS_DIR} -> ${TAR_PATH} ==="
sha_hex="$(
    tar -cf - -C "${STATE_SPACE_ROOT}" sentinels \
        | tee "${TAR_PARTIAL}" \
        | sha256sum \
        | awk '{print $1}'
)"
mv "${TAR_PARTIAL}" "${TAR_PATH}"
printf '%s  %s\n' "${sha_hex}" "${TAR_NAME}" > "${TAR_PATH}.sha256"
tar -tvf "${TAR_PATH}" > "${TAR_PATH}.list"

tar_entries="$(wc -l < "${TAR_PATH}.list")"
tar_non_dir="$(grep -vc '^d' "${TAR_PATH}.list")"
if [ "${tar_entries}" -ne "${src_entries}" ] || [ "${tar_non_dir}" -ne "${src_non_dir}" ]; then
    log "ERROR: count mismatch: folder=(${src_entries} entries, ${src_non_dir} files) vs tar=(${tar_entries} entries, ${tar_non_dir} files)"
    exit 1
fi
(cd "${NEARLINE_DIR}" && sha256sum -c "${TAR_NAME}.sha256")
tar_size="$(du -sh "${TAR_PATH}" | cut -f1)"
log "Verified ${TAR_NAME}: tar_size=${tar_size}, entries=${tar_entries}/${src_entries}, files=${tar_non_dir}/${src_non_dir}, sha256=${sha_hex}"

log "=== diskusage_report AFTER ==="
log "$(diskusage_report)"
log "=== DONE exit=0 host=$(hostname) utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
