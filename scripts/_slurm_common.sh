# Shared Slurm setup, commit check, task-ID decoder, and submission wrapper.
# Recommended submit (records EXPECTED_COMMIT and creates log dirs before sbatch):
#   bash scripts/_slurm_common.sh <launcher.sh> [sbatch args...]
# Direct sbatch (Slurm opens --output before line 1 runs, so create the log dir first):
#   mkdir -p /scratch/hamza97/meg-checkpoint4/logs /scratch/hamza97/meg-deep-validation/logs
#   sbatch --export=ALL,EXPECTED_COMMIT="$(git -C "${REPO:-/home/hamza97/meg-tokens}" rev-parse HEAD)" <launcher.sh>
set -euo pipefail

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  script="${1:?usage: $0 <launcher.sh> [sbatch args...]}"
  shift
  REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
  EXPECTED_COMMIT="${EXPECTED_COMMIT:-$(git -C "$REPO" rev-parse HEAD)}"
  export REPO EXPECTED_COMMIT
  mkdir -p "${CP4_DIR:-/scratch/hamza97/meg-checkpoint4}/logs" "${DV_DIR:-/scratch/hamza97/meg-deep-validation}/logs"
  if [ -n "${OUT_DIR:-}" ]; then mkdir -p "$OUT_DIR/logs"; fi
  exec sbatch "$@" "$script"
fi

REPO="${REPO:-/home/hamza97/meg-tokens}"
export PYTHONPATH="${REPO}${PYTHONPATH:+:${PYTHONPATH}}"
CPUS="${SLURM_CPUS_PER_TASK:-4}"
export OMP_NUM_THREADS="$CPUS" OPENBLAS_NUM_THREADS="$CPUS" MKL_NUM_THREADS="$CPUS" NUMEXPR_NUM_THREADS="$CPUS"
PY="${PY:-$REPO/.venv/bin/python}"
[ -x "$PY" ] || PY="/home/hamza97/meg-tokens/.venv/bin/python"
CFG="${CFG:-/home/hamza97/meg-tokens/tokens.toml}"
CP4_DIR="${CP4_DIR:-/scratch/hamza97/meg-checkpoint4}"
OUT_DIR="${OUT_DIR:-/scratch/hamza97/meg-checkpoint4}"

SUBJECTS=()
STREAMS=()

init_slurm_env() {
  mkdir -p "$OUT_DIR/logs"
  if [ -n "${EXPECTED_COMMIT:-}" ]; then
    local actual_commit actual_short
    actual_commit="$(git -C "$REPO" rev-parse HEAD)"
    actual_short="$(git -C "$REPO" rev-parse --short HEAD)"
    if [ "$actual_commit" != "$EXPECTED_COMMIT" ] && [ "$actual_short" != "$EXPECTED_COMMIT" ]; then
      echo "ERROR: $REPO is at $actual_commit, expected $EXPECTED_COMMIT" >&2
      exit 1
    fi
  fi
}

# Decode SLURM_ARRAY_TASK_ID into SUB, STREAM (and BAND when $1 lists bands).
decode_task_id() {
  local task_id="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID must be set}"
  if [ -z "${SUBJECTS+x}" ] || (( ${#SUBJECTS[@]} == 0 )); then
    local _sub_out _s
    _sub_out=$("$PY" -m meg_tokens.cli.main --config "$CFG" behavior subjects)
    while IFS= read -r _s; do if [ -n "$_s" ]; then SUBJECTS+=("$_s"); fi; done <<< "$_sub_out"
    (( ${#SUBJECTS[@]} > 0 )) || { echo "ERROR: empty subject list from CLI" >&2; exit 1; }
  fi
  if [ -z "${STREAMS+x}" ] || (( ${#STREAMS[@]} == 0 )); then
    local _str_out _st
    _str_out=$("$PY" -c "from meg_tokens.core import STREAMS; print('\n'.join(STREAMS))")
    while IFS= read -r _st; do if [ -n "$_st" ]; then STREAMS+=("$_st"); fi; done <<< "$_str_out"
    (( ${#STREAMS[@]} > 0 )) || { echo "ERROR: empty stream list from meg_tokens.core.STREAMS" >&2; exit 1; }
  fi
  local n_str="${#STREAMS[@]}" n_b=1
  local -a bands=()
  if [ -n "${1:-}" ]; then
    IFS=' ,' read -r -a bands <<< "$1"
    n_b="${#bands[@]}"
    (( n_b > 0 )) || { echo "ERROR: BANDS must not be empty" >&2; exit 1; }
  fi
  local stride=$((n_str * n_b)) total=$((${#SUBJECTS[@]} * n_str * n_b))
  (( task_id >= 0 && task_id < total )) || {
    echo "ERROR: SLURM_ARRAY_TASK_ID=$task_id out of range [0, $((total - 1))]" >&2
    exit 1
  }
  SUB="${SUBJECTS[$((task_id / stride))]}"
  STREAM="${STREAMS[$(((task_id % stride) / n_b))]}"
  if [ -n "${1:-}" ]; then BAND="${bands[$((task_id % n_b))]}"; fi
}

run_dv() {
  local commit
  commit="$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)"
  echo "[$(date -Is)] ${SLURM_JOB_NAME:-dv} task=${SLURM_ARRAY_TASK_ID:-0} commit=${commit} $*"
  /usr/bin/time -v "$PY" -m meg_tokens.cli.main --config "$CFG" meg deep-validation "$@"
  echo "[$(date -Is)] DONE ${SLURM_JOB_NAME:-dv} $1"
}
