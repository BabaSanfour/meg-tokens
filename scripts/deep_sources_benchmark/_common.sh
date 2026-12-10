# Shared Slurm helpers for deep-source benchmark and leakage-test launchers.
#
# Kept beyond scripts/state_space.sh (and why):
# - verify_clean_commits: same runtime_provenance(packages=("coco-pipe",)) check
#   as scripts/state_space.sh, factored once across the five launchers.
# - require_safe_out_dir: requires OUT_DIR and refuses to write into read-only
#   BENCHMARK_DIR.
# - require_verified_benchmark_dir: enforces a VERIFIED_* marker in BENCHMARK_DIR
#   before reading (reader switch).
# - decode_task_id / task_grid: decodes SLURM_ARRAY_TASK_ID via `deep-sources
#   task-grid` (state_space.sh is non-array).
# - setup_blas_threads: scales BLAS threads to CPUS when N_JOBS=1 and pins to 1
#   when N_JOBS>1 or -1 to avoid thread oversubscription.

VENV="${MEG_TOKENS_VENV:-./.venv}"
BENCHMARK_DIR="${BENCHMARK_DIR:-/scratch/hamza97/meg-tokens/BIDS/derivatives/deep-validation/checkpoint4}"
CPUS="${SLURM_CPUS_PER_TASK:-4}"
N_JOBS="${N_JOBS:-1}"

setup_blas_threads() {
    local blas_threads
    if (( N_JOBS > 1 || N_JOBS == -1 )); then
        blas_threads=1
    else
        blas_threads="$CPUS"
    fi
    export OMP_NUM_THREADS="$blas_threads" \
        OPENBLAS_NUM_THREADS="$blas_threads" \
        MKL_NUM_THREADS="$blas_threads" \
        NUMEXPR_NUM_THREADS="$blas_threads"
}

_norm_path() {
    local p="${1%/}"
    p="${p:-/}"
    realpath -m "$p" 2>/dev/null || printf '%s\n' "$p"
}

require_safe_out_dir() {
    : "${OUT_DIR:?OUT_DIR must be set (never write into read-only BENCHMARK_DIR)}"
    local out_norm bench_norm
    out_norm="$(_norm_path "$OUT_DIR")"
    bench_norm="$(_norm_path "$BENCHMARK_DIR")"
    if [ "$out_norm" = "$bench_norm" ] || [[ "$out_norm" == "$bench_norm/"* ]]; then
        echo "ERROR: OUT_DIR ($OUT_DIR) must not point into BENCHMARK_DIR ($BENCHMARK_DIR)" >&2
        exit 1
    fi
    mkdir -p "$OUT_DIR/logs"
}

require_verified_benchmark_dir() {
    local marker
    for marker in "$BENCHMARK_DIR"/VERIFIED_*; do
        if [ -f "$marker" ]; then
            return 0
        fi
    done
    echo "ERROR: BENCHMARK_DIR ($BENCHMARK_DIR) is missing a VERIFIED_* marker" >&2
    exit 1
}

verify_clean_commits() {
    EXPECTED_COMMIT="${EXPECTED_COMMIT:?set EXPECTED_COMMIT to the meg-tokens commit hash}"
    COCO_PIPE_EXPECTED_COMMIT="${COCO_PIPE_EXPECTED_COMMIT:?set COCO_PIPE_EXPECTED_COMMIT hash}"
    if [ ! -x "${VENV}/bin/python" ]; then
        echo "ERROR: venv python not found or not executable: ${VENV}/bin/python" >&2
        exit 1
    fi
    "${VENV}/bin/python" -B -P - \
        "$EXPECTED_COMMIT" "$COCO_PIPE_EXPECTED_COMMIT" <<'PY'
import re
import sys
from meg_tokens.io.provenance import runtime_provenance

meg = runtime_provenance(packages=("coco-pipe",))
meg_sha = meg["git_commit"]
if meg_sha != sys.argv[1]:
    raise SystemExit(
        f"ERROR: meg-tokens commit ({meg_sha}) != EXPECTED_COMMIT ({sys.argv[1]})"
    )
if meg.get("git_dirty"):
    raise SystemExit("ERROR: meg-tokens checkout has a dirty git working tree")
ver = meg["versions"]["coco-pipe"]
match = re.search(r"\(git ([0-9a-f]{40})\)", str(ver))
if not match:
    raise SystemExit(f"ERROR: coco-pipe version lacks a git commit hash: {ver!r}")
coco_sha = match.group(1)
if coco_sha != sys.argv[2]:
    raise SystemExit(
        f"ERROR: coco-pipe commit ({coco_sha}) != COCO_PIPE_EXPECTED_COMMIT ({sys.argv[2]})"
    )
print(f"commit={meg_sha} coco_pipe={coco_sha}")
PY
}

task_grid() {
    local stage="${1:?stage required}"
    local task_id="${2:-}"
    local -a extra=()
    if [ -n "$task_id" ]; then
        extra+=(--task-id "$task_id")
    fi
    if [ -n "${SUBJECT_SCOPE:-}" ]; then
        extra+=(--scope "$SUBJECT_SCOPE")
    fi
    if [ -n "${BANDS:-}" ] && [[ "$stage" == "benchmark-injection" || "$stage" == "benchmark-controls" ]]; then
        local -a band_list
        read -r -a band_list <<< "${BANDS//,/ }"
        if (( ${#band_list[@]} > 0 )); then
            extra+=(--bands "${band_list[@]}")
        fi
    fi
    "${VENV}/bin/meg-tokens" --config "$CONFIG" deep-sources task-grid \
        --stage "$stage" "${extra[@]}"
}

decode_task_id() {
    local stage="${1:?stage required}"
    local task_id="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID must be set}"
    local decoded band=""
    decoded="$(task_grid "$stage" "$task_id")"
    IFS=$'\t' read -r SUB STREAM band <<< "$decoded"
    if [ -n "$band" ] && [ "$band" != "-" ]; then
        BAND="$band"
    fi
}
