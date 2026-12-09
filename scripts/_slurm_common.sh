# Shared Slurm setup, commit check, task-ID decoder, inventory, and submit wrapper.
# Recommended submit (records EXPECTED_COMMIT, checks clean tree, derives --array):
#   bash scripts/_slurm_common.sh <launcher.sh> [sbatch args...]
# File-count inventory (counts .h5 files without opening them):
#   bash scripts/_slurm_common.sh --inventory <out_dir> <band>
set -euo pipefail

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
else
  REPO="${REPO:-/home/hamza97/meg-tokens}"
fi
export PYTHONPATH="${REPO}${PYTHONPATH:+:${PYTHONPATH}}"

CPUS="${SLURM_CPUS_PER_TASK:-4}"
N_JOBS="${N_JOBS:-1}"
if (( N_JOBS > 1 || N_JOBS == -1 )); then
  _BLAS_THREADS=1
else
  _BLAS_THREADS="$CPUS"
fi
export OMP_NUM_THREADS="$_BLAS_THREADS" \
  OPENBLAS_NUM_THREADS="$_BLAS_THREADS" \
  MKL_NUM_THREADS="$_BLAS_THREADS" \
  NUMEXPR_NUM_THREADS="$_BLAS_THREADS"

PY="${PY:-$REPO/.venv/bin/python}"
CFG="${CFG:-$REPO/tokens.toml}"
OSC_DIR="${OSC_DIR:-/scratch/hamza97/meg-osc}"
OUT_DIR="${OUT_DIR:-$OSC_DIR}"

SUBJECTS=()
STREAMS=()

_require_runtime_paths() {
  if [ ! -x "$PY" ]; then
    echo "ERROR: Python executable not found or not executable: $PY" >&2
    exit 1
  fi
  if [ ! -f "$CFG" ]; then
    echo "ERROR: Config file not found: $CFG" >&2
    exit 1
  fi
}

_require_clean_commit() {
  : "${EXPECTED_COMMIT:?EXPECTED_COMMIT must be set}"
  local dirty actual_commit actual_short
  dirty="$(git -C "$REPO" status --porcelain)"
  if [ -n "$dirty" ]; then
    echo "ERROR: $REPO has uncommitted changes" >&2
    echo "$dirty" >&2
    exit 1
  fi
  actual_commit="$(git -C "$REPO" rev-parse HEAD)"
  actual_short="$(git -C "$REPO" rev-parse --short HEAD)"
  if [ "$actual_commit" != "$EXPECTED_COMMIT" ] && [ "$actual_short" != "$EXPECTED_COMMIT" ]; then
    echo "ERROR: $REPO is at $actual_commit ($actual_short), expected $EXPECTED_COMMIT" >&2
    exit 1
  fi
}

init_slurm_env() {
  _require_runtime_paths
  _require_clean_commit
  mkdir -p "$OUT_DIR/logs"
}

load_subjects() {
  local scope="${1:-all}" _sub_out _s
  SUBJECTS=()
  if [ "$scope" = "ctrl" ]; then
    _sub_out=$("$PY" -c "from meg_tokens.workflows import deep_constants as d; \
print('\n'.join(d.CTRL_SUBJECTS))")
  elif [ "$scope" = "all" ]; then
    _sub_out=$("$PY" -m meg_tokens.cli.main --config "$CFG" behavior subjects)
  else
    echo "ERROR: unknown SUBJECT_SCOPE='$scope' (expected 'all' or 'ctrl')" >&2
    exit 1
  fi
  while IFS= read -r _s; do
    if [ -n "$_s" ]; then
      SUBJECTS+=("$_s")
    fi
  done <<< "$_sub_out"
  if (( ${#SUBJECTS[@]} == 0 )); then
    echo "ERROR: empty subject list for scope '$scope'" >&2
    exit 1
  fi
}

load_streams() {
  local _str_out _st
  STREAMS=()
  _str_out=$("$PY" -c "from meg_tokens.core import STREAMS; print('\n'.join(STREAMS))")
  while IFS= read -r _st; do
    if [ -n "$_st" ]; then
      STREAMS+=("$_st")
    fi
  done <<< "$_str_out"
  if (( ${#STREAMS[@]} == 0 )); then
    echo "ERROR: empty stream list from meg_tokens.core.STREAMS" >&2
    exit 1
  fi
}

derive_array_size() {
  local scope="${1:?scope required}"
  local bands_spec="${2:-none}"
  local n_b=1
  local -a bands=()
  if [ "${SUBJECTS+set}" != "set" ] || (( ${#SUBJECTS[@]} == 0 )); then
    load_subjects "$scope"
  fi
  if [ "${STREAMS+set}" != "set" ] || (( ${#STREAMS[@]} == 0 )); then
    load_streams
  fi
  if [ "$bands_spec" = "all" ]; then
    bands_spec="$("$PY" -c "from meg_tokens.meg.band_power import BANDS; print(' '.join(BANDS))")"
  fi
  if [ "$bands_spec" != "none" ] && [ -n "$bands_spec" ]; then
    IFS=' ,' read -r -a bands <<< "$bands_spec"
    n_b="${#bands[@]}"
    if (( n_b == 0 )); then
      echo "ERROR: BANDS must not be empty" >&2
      exit 1
    fi
  fi
  echo $((${#SUBJECTS[@]} * ${#STREAMS[@]} * n_b))
}

# Decode SLURM_ARRAY_TASK_ID into SUB, STREAM (and BAND when $1 lists bands).
decode_task_id() {
  local task_id="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID must be set}"
  if [ "${SUBJECTS+set}" != "set" ] || (( ${#SUBJECTS[@]} == 0 )); then
    load_subjects "${SUBJECT_SCOPE:-all}"
  fi
  if [ "${STREAMS+set}" != "set" ] || (( ${#STREAMS[@]} == 0 )); then
    load_streams
  fi
  local n_str="${#STREAMS[@]}" n_b=1
  local -a bands=()
  if [ -n "${1:-}" ]; then
    IFS=' ,' read -r -a bands <<< "$1"
    n_b="${#bands[@]}"
    if (( n_b == 0 )); then
      echo "ERROR: BANDS must not be empty" >&2
      exit 1
    fi
  fi
  local stride=$((n_str * n_b)) total=$((${#SUBJECTS[@]} * n_str * n_b))
  if (( task_id < 0 || task_id >= total )); then
    echo "ERROR: SLURM_ARRAY_TASK_ID=$task_id out of range [0, $((total - 1))]" >&2
    exit 1
  fi
  SUB="${SUBJECTS[$((task_id / stride))]}"
  STREAM="${STREAMS[$(((task_id % stride) / n_b))]}"
  if [ -n "${1:-}" ]; then
    BAND="${bands[$((task_id % n_b))]}"
  fi
}

# Count closed_loop and buried_cortex HDF5 outputs for one band without opening files.
count_closed_loop_outputs() {
  local out_dir="${1:?usage: count_closed_loop_outputs <out_dir> <band>}"
  local band="${2:?usage: count_closed_loop_outputs <out_dir> <band>}"
  local subdir dir count
  for subdir in closed_loop buried_cortex; do
    dir="$out_dir/$subdir"
    if [ -d "$dir" ]; then
      count="$(
        find "$dir" -maxdepth 1 -type f -name "sub-*_proc-*_band-${band}_*.h5" \
          | wc -l | tr -d '[:space:]'
      )"
    else
      count=0
    fi
    printf '%s\tband=%s\tpresent=%d\n' "$subdir" "$band" "$count"
  done
}

run_dv() {
  local commit has_n_jobs=0 arg
  for arg in "$@"; do
    if [ "$arg" = "--n-jobs" ] || [[ "$arg" == --n-jobs=* ]]; then
      has_n_jobs=1
      break
    fi
  done
  local -a extra=()
  if (( ! has_n_jobs )); then
    extra=(--n-jobs "$N_JOBS")
  fi
  commit="$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)"
  echo "[$(date -Is)] ${SLURM_JOB_NAME:-dv} task=${SLURM_ARRAY_TASK_ID:-0}" \
    "commit=${commit} $* ${extra[*]+"${extra[*]}"}"
  /usr/bin/time -v "$PY" -m meg_tokens.cli.main --config "$CFG" \
    meg deep-validation "$@" ${extra[@]+"${extra[@]}"}
  echo "[$(date -Is)] DONE ${SLURM_JOB_NAME:-dv} $1"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  if [[ "${1:-}" == "--inventory" ]]; then
    shift
    count_closed_loop_outputs \
      "${1:?usage: $0 --inventory <out_dir> <band>}" \
      "${2:?usage: $0 --inventory <out_dir> <band>}"
    exit 0
  fi
  script="${1:?usage: $0 <launcher.sh> [sbatch args...]}"
  shift
  if [ ! -f "$script" ]; then
    echo "ERROR: Launcher script not found: $script" >&2
    exit 1
  fi
  _require_runtime_paths
  EXPECTED_COMMIT="${EXPECTED_COMMIT:-$(git -C "$REPO" rev-parse HEAD)}"
  _require_clean_commit
  export REPO EXPECTED_COMMIT
  mkdir -p "${OSC_DIR}/logs" "${DV_DIR:-/scratch/hamza97/meg-deep-validation}/logs"
  if [ -n "${OUT_DIR:-}" ]; then
    mkdir -p "$OUT_DIR/logs"
  fi
  has_array=0
  for arg in "$@"; do
    case "$arg" in
      --array|--array=*|-a|-a*) has_array=1; break ;;
    esac
  done
  if (( ! has_array )); then
    script_scope="$(sed -n 's/^# ARRAY_SUBJECT_SCOPE=//p' "$script" | head -n 1)"
    script_bands="$(sed -n 's/^# ARRAY_DEFAULT_BANDS=//p' "$script" | head -n 1)"
    scope="${SUBJECT_SCOPE:-$script_scope}"
    if [ -n "$scope" ]; then
      if [ "$script_bands" = "none" ] || [ -z "$script_bands" ]; then
        bands_spec="none"
      else
        bands_spec="${BANDS:-$script_bands}"
      fi
      total="$(derive_array_size "$scope" "$bands_spec")"
      if (( total <= 0 )); then
        echo "ERROR: derived array size is $total" >&2
        exit 1
      fi
      set -- "--array=0-$((total - 1))" "$@"
    fi
  fi
  exec "${SBATCH_BIN:-sbatch}" "$@" "$script"
fi
