#!/bin/bash
# Move the five robustness check-cell step directories from
# state_space_analysis/robustness/<cell>/steps/ to state_space/robustness/<cell>/,
# update each moved config.toml output_root and the ica_lcmv trial_tables symlink,
# archive each cell to nearline with .list and .sha256, verify member counts and
# checksums, and only then remove each obsolete steps_config.toml.
#
# Run as a SLURM job (227 GiB of tar + sha256sum does not belong on a login node):
#   sbatch scripts/move_state_space_robustness_steps.sh

#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --job-name=ss-move-robustness
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --output=/project/rrg-kjerbi/hamza97/meg-tokens/archive/state_space_robustness_slurm-%j.out

set -euo pipefail

BIDS_ROOT="${BIDS_ROOT:-/scratch/hamza97/meg-tokens/BIDS}"
STATE_SPACE_ROOT="${STATE_SPACE_ROOT:-${BIDS_ROOT}/derivatives/state_space}"
ANALYSIS_ROOT="${ANALYSIS_ROOT:-${BIDS_ROOT}/derivatives/state_space_analysis}"
NEARLINE_DIR="${NEARLINE_DIR:-/nearline/rrg-kjerbi/hamza97/meg-tokens}"
ARCHIVE_DIR="${ARCHIVE_DIR:-/project/rrg-kjerbi/hamza97/meg-tokens/archive}"
STEPS_COMMIT="${STEPS_COMMIT:-61e5928}"
DATE_STAMP="${DATE_STAMP:-$(date -u +%Y-%m-%d)}"
LOG_FILE="${ARCHIVE_DIR}/state_space_robustness_${DATE_STAMP}.log"
CELLS=(ica_sloreta dss_lcmv ica_lcmv dss_induced dss_sloreta_log10)
MIN_NEARLINE_FREE_GIB=300
MIN_NEARLINE_FREE_FILES=15

mkdir -p "${ARCHIVE_DIR}"
exec > >(tee -a "${LOG_FILE}") 2>&1

log() {
    printf '%s\n' "$*"
}

log "=== START state_space_robustness move+archive host=$(hostname) utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) ==="

# 1. Preflight checks: refuse to start on any conflict or insufficient nearline quota.
log "=== PREFLIGHT CHECKS ==="
test -d "${STATE_SPACE_ROOT}" || { log "ERROR: missing ${STATE_SPACE_ROOT}"; exit 1; }
test -d "${NEARLINE_DIR}" || { log "ERROR: missing or unmounted ${NEARLINE_DIR}"; exit 1; }
command -v diskusage_report >/dev/null 2>&1 || { log "ERROR: diskusage_report not found"; exit 1; }

for cell in "${CELLS[@]}"; do
    src="${ANALYSIS_ROOT}/robustness/${cell}/steps"
    dst="${STATE_SPACE_ROOT}/robustness/${cell}"
    old_cfg="${ANALYSIS_ROOT}/robustness/${cell}/steps_config.toml"
    tar_base="${NEARLINE_DIR}/meg-tokens_state_space_robustness_${cell}_${STEPS_COMMIT}.tar"
    if [ -e "${dst}" ]; then
        log "ERROR: target already exists: ${dst}"
        exit 1
    fi
    if [ ! -d "${src}" ]; then
        log "ERROR: source steps directory missing: ${src}"
        exit 1
    fi
    if [ ! -f "${src}/config.toml" ] || [ ! -f "${old_cfg}" ]; then
        log "ERROR: expected config.toml and steps_config.toml missing for ${cell}"
        exit 1
    fi
    if ! cmp -s "${src}/config.toml" "${old_cfg}"; then
        log "ERROR: ${src}/config.toml and ${old_cfg} differ"
        exit 1
    fi
    for suffix in "" ".sha256" ".list" ".partial"; do
        if [ -e "${tar_base}${suffix}" ]; then
            log "ERROR: nearline archive target already exists: ${tar_base}${suffix}"
            exit 1
        fi
    done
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

# Temporarily allow creating state_space/robustness/ if state_space is locked read-only.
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

mkdir -p "${STATE_SPACE_ROOT}/robustness"

# 2. Move each cell, update config.toml output_root, fix ica_lcmv symlink, archive and verify,
#    then remove obsolete steps_config.toml.
for cell in "${CELLS[@]}"; do
    src="${ANALYSIS_ROOT}/robustness/${cell}/steps"
    dst="${STATE_SPACE_ROOT}/robustness/${cell}"
    old_cfg="${ANALYSIS_ROOT}/robustness/${cell}/steps_config.toml"
    tar_name="meg-tokens_state_space_robustness_${cell}_${STEPS_COMMIT}.tar"
    tar_path="${NEARLINE_DIR}/${tar_name}"
    tar_partial="${tar_path}.partial"

    log "=== [${cell}] Step 1: Move ${src} -> ${dst} ==="
    mv "${src}" "${dst}"

    log "=== [${cell}] Step 2: Update output_root in ${dst}/config.toml ==="
    python3 - "${dst}/config.toml" "${src}" "${dst}" <<'PY'
from pathlib import Path
import sys

cfg_path, old_root, new_root = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
old_line = f'output_root = "{old_root}"'
new_line = f'output_root = "{new_root}"'
lines = cfg_path.read_text(encoding="utf-8").splitlines(keepends=True)
matches = [i for i, ln in enumerate(lines) if ln.rstrip("\r\n") == old_line]
if len(matches) != 1:
    raise SystemExit(f"ERROR: expected 1 output_root match in {cfg_path}, found {len(matches)}")
idx = matches[0]
ending = lines[idx][len(old_line):]
lines[idx] = new_line + ending
cfg_path.write_text("".join(lines), encoding="utf-8")
print(f"  old: {old_line}")
print(f"  new: {new_line}")
PY

    if [ "${cell}" = "ica_lcmv" ]; then
        new_link="${STATE_SPACE_ROOT}/robustness/ica_sloreta/trial_tables"
        log "=== [${cell}] Step 2b: Re-point trial_tables symlink -> ${new_link} ==="
        ln -sfn "${new_link}" "${dst}/trial_tables"
        log "  symlink: $(ls -l "${dst}/trial_tables")"
    fi
    test -d "${dst}/trial_tables" || { log "ERROR: broken trial_tables in ${dst}"; exit 1; }

    src_size="$(du -sh "${dst}" | cut -f1)"
    src_entries="$(find "${dst}" | wc -l)"
    src_non_dir="$(find "${dst}" \( -type f -o -type l \) | wc -l)"
    log "=== [${cell}] Step 3: Archive ${dst} (size=${src_size}, entries=${src_entries}, files_and_links=${src_non_dir}) -> ${tar_path} ==="
    # Default tar stores symlinks as links (no -h). Hash the stream on creation, write .partial,
    # move into place, then re-read from nearline to verify the stored copy.
    sha_hex="$(
        tar -cf - -C "${STATE_SPACE_ROOT}/robustness" "${cell}" \
            | tee "${tar_partial}" \
            | sha256sum \
            | awk '{print $1}'
    )"
    mv "${tar_partial}" "${tar_path}"
    printf '%s  %s\n' "${sha_hex}" "${tar_name}" > "${tar_path}.sha256"
    tar -tvf "${tar_path}" > "${tar_path}.list"

    log "=== [${cell}] Step 4: Verify member count and sha256 on nearline ==="
    tar_entries="$(wc -l < "${tar_path}.list")"
    tar_non_dir="$(grep -vc '^d' "${tar_path}.list")"
    if [ "${tar_entries}" -ne "${src_entries}" ] || [ "${tar_non_dir}" -ne "${src_non_dir}" ]; then
        log "ERROR: count mismatch for ${tar_name}: folder=(${src_entries} total, ${src_non_dir} files+links) vs tar=(${tar_entries} total, ${tar_non_dir} files+links)"
        exit 1
    fi
    (cd "${NEARLINE_DIR}" && sha256sum -c "${tar_name}.sha256")
    tar_size="$(du -sh "${tar_path}" | cut -f1)"
    tar_sha="$(cut -d' ' -f1 "${tar_path}.sha256")"
    log "Verified ${tar_name}: tar_size=${tar_size}, entries=${tar_entries}/${src_entries}, files_and_links=${tar_non_dir}/${src_non_dir}, sha256=${tar_sha}"

    log "=== [${cell}] Step 5: Remove obsolete ${old_cfg} (archive verified) ==="
    rm -f "${old_cfg}"
done

log "=== POST-EXECUTION VERIFICATION ==="
for cell in "${CELLS[@]}"; do
    dst="${STATE_SPACE_ROOT}/robustness/${cell}"
    test -d "${dst}" && test -f "${dst}/config.toml" && test -d "${dst}/trial_tables"
    test ! -e "${ANALYSIS_ROOT}/robustness/${cell}/steps"
    test ! -e "${ANALYSIS_ROOT}/robustness/${cell}/steps_config.toml"
    log "  OK ${cell}: ${dst} (size=$(du -sh "${dst}" | cut -f1), entries=$(find "${dst}" | wc -l))"
done

log "=== diskusage_report AFTER ==="
log "$(diskusage_report)"
log "=== DONE exit=0 host=$(hostname) utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
