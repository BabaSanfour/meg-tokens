#!/bin/bash
# Archive the locked state_space/sentinels/ folder (32 participants x 2 streams)
# to nearline with .list and .sha256, verify member counts and checksum, and
# record every step in the project archive log.
#
# Run on a fir login node inside tmux: /nearline is not mounted on compute nodes.
#   tmux new -s ss-sentinels-archive
#   EXPECTED_COMMIT=<meg-sha> bash scripts/archive_state_space_sentinels.sh

set -euo pipefail

BIDS_ROOT="${BIDS_ROOT:-/scratch/hamza97/meg-tokens/BIDS}"
STATE_SPACE_ROOT="${STATE_SPACE_ROOT:-${BIDS_ROOT}/derivatives/state_space}"
SENTINELS_DIR="${STATE_SPACE_ROOT}/sentinels"
NEARLINE_DIR="${NEARLINE_DIR:-/nearline/rrg-kjerbi/hamza97/meg-tokens}"
ARCHIVE_DIR="${ARCHIVE_DIR:-/project/rrg-kjerbi/hamza97/meg-tokens/archive}"
DATE_STAMP="${DATE_STAMP:-$(date -u +%Y-%m-%d)}"
LOG_FILE="${ARCHIVE_DIR}/state_space_sentinels_archive_${DATE_STAMP}.log"
MIN_NEARLINE_FREE_GIB=5
MIN_NEARLINE_FREE_FILES=5
EXPECTED_FILES=64

: "${EXPECTED_COMMIT:?set EXPECTED_COMMIT to the meg-tokens commit that extracted sentinels}"
SHORT_COMMIT="${EXPECTED_COMMIT:0:7}"
TAR_NAME="meg-tokens_state_space_sentinels_${SHORT_COMMIT}.tar"
TAR_PATH="${NEARLINE_DIR}/${TAR_NAME}"
TAR_PARTIAL="${TAR_PATH}.partial"

mkdir -p "${ARCHIVE_DIR}"
exec > >(tee -a "${LOG_FILE}") 2>&1

log() {
    printf '%s\n' "$*"
}

cleanup() {
    local rc=$?
    if [ "${rc}" -ne 0 ]; then
        log "=== ABORTED exit=${rc} host=$(hostname) utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
    fi
}
trap cleanup EXIT

log "=== START state_space_sentinels archive host=$(hostname) utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) ==="

# 1. Preflight checks: source locked with 64 files, nearline mounted, clean target, quota.
log "=== PREFLIGHT CHECKS ==="
test -d "${STATE_SPACE_ROOT}" || { log "ERROR: missing ${STATE_SPACE_ROOT}"; exit 1; }
test -d "${SENTINELS_DIR}" || { log "ERROR: missing ${SENTINELS_DIR}"; exit 1; }
test -d "${NEARLINE_DIR}" || { log "ERROR: missing or unmounted ${NEARLINE_DIR}"; exit 1; }
command -v diskusage_report >/dev/null 2>&1 || { log "ERROR: diskusage_report not found"; exit 1; }

n_h5="$(find "${SENTINELS_DIR}" -maxdepth 1 -type f -name '*_sentinels.h5' | wc -l)"
n_dss="$(find "${SENTINELS_DIR}" -maxdepth 1 -type f -name '*_proc-dss_sentinels.h5' | wc -l)"
n_ica="$(find "${SENTINELS_DIR}" -maxdepth 1 -type f -name '*_proc-ica_sentinels.h5' | wc -l)"
if [ "${n_h5}" -ne "${EXPECTED_FILES}" ] || [ "${n_dss}" -ne 32 ] || [ "${n_ica}" -ne 32 ]; then
    log "ERROR: expected ${EXPECTED_FILES} sentinel files (32 dss, 32 ica), found ${n_h5} (${n_dss} dss, ${n_ica} ica)"
    exit 1
fi
if [ -n "$(find "${SENTINELS_DIR}" -perm /222 -not -type l -print -quit)" ]; then
    log "ERROR: ${SENTINELS_DIR} is not locked read-only (run chmod -R a-w first)"
    exit 1
fi

for suffix in "" ".sha256" ".list" ".partial"; do
    if [ -e "${TAR_PATH}${suffix}" ]; then
        log "ERROR: nearline archive already exists: ${TAR_PATH}${suffix}"
        exit 1
    fi
done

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

# 2. Archive to nearline with .list and .sha256 and verify.
src_size="$(du -sh "${SENTINELS_DIR}" | cut -f1)"
src_entries="$(find "${SENTINELS_DIR}" | wc -l)"
src_non_dir="$(find "${SENTINELS_DIR}" -type f | wc -l)"
log "=== Archive ${SENTINELS_DIR} (size=${src_size}, entries=${src_entries}, files=${src_non_dir}) -> ${TAR_PATH} ==="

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
