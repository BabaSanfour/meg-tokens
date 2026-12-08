# Shared Slurm setup and task-ID decoder for checkpoint4 and deep_validation launchers.
set -euo pipefail

REPO="${REPO:-/home/hamza97/meg-tokens}"
if [ -z "${EXPECTED_COMMIT:-}" ]; then
  echo "ERROR: EXPECTED_COMMIT must be set to the expected git commit hash" >&2
  exit 1
fi
ACTUAL_FULL=$(git -C "$REPO" rev-parse HEAD)
EXPECTED_FULL=$(git -C "$REPO" rev-parse --verify "${EXPECTED_COMMIT}^{commit}")
if [ "$ACTUAL_FULL" != "$EXPECTED_FULL" ]; then
  echo "ERROR: expected commit $EXPECTED_COMMIT ($EXPECTED_FULL), found $ACTUAL_FULL" >&2
  exit 1
fi
if [ -n "$(git -C "$REPO" status --porcelain)" ]; then
  echo "ERROR: dirty working tree in $REPO" >&2
  exit 1
fi
COMMIT_SHORT="${ACTUAL_FULL:0:7}"

export PYTHONPATH="${REPO}${PYTHONPATH:+:${PYTHONPATH}}"
CPUS="${SLURM_CPUS_PER_TASK:-4}"
export OMP_NUM_THREADS="$CPUS" OPENBLAS_NUM_THREADS="$CPUS" MKL_NUM_THREADS="$CPUS" NUMEXPR_NUM_THREADS="$CPUS"
PY="${PY:-/home/hamza97/meg-tokens/.venv/bin/python}"
CFG="${CFG:-/home/hamza97/meg-tokens/tokens.toml}"
CP4_DIR="${CP4_DIR:-/scratch/hamza97/meg-checkpoint4}"
OUT_DIR="${OUT_DIR:-/scratch/hamza97/meg-checkpoint4}"
mkdir -p "$OUT_DIR/logs"

SUBJECTS=(
  H01 H02 H03 H04 H05 H06 H07 H08
  H09 H10 H11 H12 H13 H14 H15 H16
  H17 H18 H19 H20 H21 H22 H23 H24
  H25 H26 H27 H28 H29 H30 H31 H32
)
STREAMS=(dss ica)

# Decode SLURM_ARRAY_TASK_ID into SUB, STREAM (and BAND when $1 lists bands).
decode_task_id() {
  local task_id="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID must be set}"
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
