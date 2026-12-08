# Shared Slurm setup, task-ID decoder, and pre-submission log-dir helper.
# Submit via: bash scripts/_slurm_common.sh <launcher.sh> [sbatch args...]
set -euo pipefail

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  script="${1:?usage: $0 <launcher.sh> [sbatch args...]}"
  shift
  while IFS= read -r path; do
    [ -n "$path" ] && mkdir -p "$(dirname "$path")"
  done < <(sed -n 's/^#SBATCH[[:space:]]*--\(output\|error\)=//p' "$script")
  exec sbatch "$@" "$script"
fi

REPO="${REPO:-/home/hamza97/meg-tokens}"
: "${EXPECTED_COMMIT:?EXPECTED_COMMIT must be set to the expected git commit hash}"
ACTUAL_FULL=$(git -C "$REPO" rev-parse HEAD)
EXPECTED_FULL=$(git -C "$REPO" rev-parse --verify "${EXPECTED_COMMIT}^{commit}")
[ "$ACTUAL_FULL" = "$EXPECTED_FULL" ] || { echo "ERROR: expected $EXPECTED_COMMIT ($EXPECTED_FULL), found $ACTUAL_FULL" >&2; exit 1; }
[ -z "$(git -C "$REPO" status --porcelain)" ] || { echo "ERROR: dirty working tree in $REPO" >&2; exit 1; }
COMMIT_SHORT="${ACTUAL_FULL:0:7}"

export PYTHONPATH="${REPO}${PYTHONPATH:+:${PYTHONPATH}}"
CPUS="${SLURM_CPUS_PER_TASK:-4}"
export OMP_NUM_THREADS="$CPUS" OPENBLAS_NUM_THREADS="$CPUS" MKL_NUM_THREADS="$CPUS" NUMEXPR_NUM_THREADS="$CPUS"
PY="${PY:-/home/hamza97/meg-tokens/.venv/bin/python}"
CFG="${CFG:-/home/hamza97/meg-tokens/tokens.toml}"
CP4_DIR="${CP4_DIR:-/scratch/hamza97/meg-checkpoint4}"
OUT_DIR="${OUT_DIR:-/scratch/hamza97/meg-checkpoint4}"

SUBJECTS=()
STREAMS=(dss ica)

# Decode SLURM_ARRAY_TASK_ID into SUB, STREAM (and BAND when $1 lists bands).
decode_task_id() {
  local task_id="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID must be set}"
  if [ -z "${SUBJECTS+x}" ] || (( ${#SUBJECTS[@]} == 0 )); then
    local _sub_out _s
    _sub_out=$("$PY" -m meg_tokens.cli.main --config "$CFG" meg deep-validation subjects)
    while IFS= read -r _s; do [ -n "$_s" ] && SUBJECTS+=("$_s"); done <<< "$_sub_out"
    (( ${#SUBJECTS[@]} > 0 )) || { echo "ERROR: empty subject list from CLI" >&2; exit 1; }
  fi
  local n_str="${#STREAMS[@]}" n_b=1
  local -a bands=()
  if [ -n "${1:-}" ]; then
    IFS=' ,' read -r -a bands <<< "$1"
    n_b="${#bands[@]}"
    (( n_b > 0 )) || { echo "ERROR: BANDS must not be empty" >&2; exit 1; }
  fi
  local stride=$((n_str * n_b)) total=$((${#SUBJECTS[@]} * n_str * n_b))
  if [ -n "${SLURM_ARRAY_TASK_COUNT:-}" ] && (( SLURM_ARRAY_TASK_COUNT != total || ${SLURM_ARRAY_TASK_MIN:-0} != 0 || ${SLURM_ARRAY_TASK_MAX:-$((total - 1))} != total - 1 )); then
    echo "ERROR: array ${SLURM_ARRAY_TASK_MIN:-?}-${SLURM_ARRAY_TASK_MAX:-?} (count=${SLURM_ARRAY_TASK_COUNT}) != expected 0-$((total - 1)) (${#SUBJECTS[@]}x${n_str}x${n_b}=${total})" >&2
    exit 1
  fi
  (( task_id >= 0 && task_id < total )) || {
    echo "ERROR: SLURM_ARRAY_TASK_ID=$task_id out of range [0, $((total - 1))]" >&2
    exit 1
  }
  SUB="${SUBJECTS[$((task_id / stride))]}"
  STREAM="${STREAMS[$(((task_id % stride) / n_b))]}"
  if [ -n "${1:-}" ]; then BAND="${bands[$((task_id % n_b))]}"; fi
}

run_dv() {
  echo "[$(date -Is)] ${SLURM_JOB_NAME:-dv} task=${SLURM_ARRAY_TASK_ID:-0} commit=${COMMIT_SHORT} $*"
  /usr/bin/time -v "$PY" -m meg_tokens.cli.main --config "$CFG" meg deep-validation "$@"
  echo "[$(date -Is)] DONE ${SLURM_JOB_NAME:-dv} $1"
}
