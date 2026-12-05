#!/bin/bash
# Run state-space analysis steps (trial-tables, pca, geometry) from one TOML specification.
# Never run this command directly on a login node; submit via sbatch from a clean git checkout.
#
#   EXPECTED_COMMIT=<meg-tokens-sha> COCO_PIPE_EXPECTED_COMMIT=<coco-pipe-sha> \
#       sbatch scripts/state_space.sh /path/to/main.toml
#   EXPECTED_COMMIT=<meg-tokens-sha> COCO_PIPE_EXPECTED_COMMIT=<coco-pipe-sha> \
#       sbatch scripts/state_space.sh /path/to/main.toml pca
#   EXPECTED_COMMIT=<meg-tokens-sha> COCO_PIPE_EXPECTED_COMMIT=<coco-pipe-sha> \
#       MEG_TOKENS_VENV=/path/to/venv sbatch scripts/state_space.sh /path/to/main.toml

#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --job-name=state-space
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/state-space-%j.out

set -euo pipefail

CONFIG="${1:?usage: EXPECTED_COMMIT=<sha> COCO_PIPE_EXPECTED_COMMIT=<sha> sbatch scripts/state_space.sh <config.toml> [all|trial-tables|pca|geometry]}"
STAGE="${2:-all}"
VENV="${MEG_TOKENS_VENV:-./.venv}"
EXPECTED_COMMIT="${EXPECTED_COMMIT:?set EXPECTED_COMMIT to the full meg-tokens git commit hash to run}"
COCO_PIPE_EXPECTED_COMMIT="${COCO_PIPE_EXPECTED_COMMIT:?set COCO_PIPE_EXPECTED_COMMIT to the full coco-pipe git commit hash to run}"

# Refuse to run unless meg-tokens is a clean git checkout at EXPECTED_COMMIT.
if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    echo "ERROR: refusing to run outside a git checkout" >&2
    exit 1
fi
HEAD_COMMIT="$(git rev-parse HEAD)"
if [ "$HEAD_COMMIT" != "$EXPECTED_COMMIT" ]; then
    echo "ERROR: HEAD (${HEAD_COMMIT}) does not match EXPECTED_COMMIT (${EXPECTED_COMMIT})" >&2
    exit 1
fi
DIRTY="$(git status --porcelain)"
if [ -n "$DIRTY" ]; then
    echo "ERROR: refusing to run with a dirty git working tree:" >&2
    echo "$DIRTY" >&2
    exit 1
fi

# Verify coco-pipe commit: git rev-parse (clean tree) for editable checkouts,
# or PEP 610 direct_url.json (vcs_info.commit_id) for pinned site-packages installs.
COCO_INFO="$("${VENV}/bin/python" -c '
import importlib.metadata, json, pathlib, subprocess, sys
import coco_pipe

repo_dir = pathlib.Path(coco_pipe.__file__).resolve().parents[1]
top_proc = subprocess.run(
    ["git", "-C", str(repo_dir), "rev-parse", "--show-toplevel"],
    capture_output=True,
    text=True,
)
if top_proc.returncode == 0 and pathlib.Path(top_proc.stdout.strip()).resolve() == repo_dir:
    head = subprocess.check_output(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True
    ).strip()
    dirty = subprocess.check_output(
        ["git", "-C", str(repo_dir), "status", "--porcelain"], text=True
    ).strip()
    print(f"git\t{head}\t{int(bool(dirty))}\t{repo_dir}")
    sys.exit(0)

dist = importlib.metadata.distribution("coco-pipe")
raw = dist.read_text("direct_url.json")
if not raw:
    print(f"missing\t\t0\t{repo_dir}")
    sys.exit(0)
data = json.loads(raw)
vcs = data.get("vcs_info") or {}
commit = vcs.get("commit_id") or ""
print(f"direct_url.json\t{commit}\t0\t{repo_dir}")
')"
IFS=$'\t' read -r COCO_SRC COCO_HEAD COCO_DIRTY COCO_DIR <<< "$COCO_INFO"
if [ -z "$COCO_HEAD" ]; then
    echo "ERROR: could not read coco-pipe commit from git or direct_url.json (${COCO_DIR})" >&2
    exit 1
fi
if [ "$COCO_HEAD" != "$COCO_PIPE_EXPECTED_COMMIT" ]; then
    echo "ERROR: coco-pipe commit (${COCO_HEAD}, source=${COCO_SRC}) != COCO_PIPE_EXPECTED_COMMIT (${COCO_PIPE_EXPECTED_COMMIT})" >&2
    exit 1
fi
if [ "$COCO_DIRTY" != "0" ]; then
    echo "ERROR: coco-pipe checkout at ${COCO_DIR} has a dirty git working tree" >&2
    exit 1
fi

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MEG_TOKENS_NUM_WORKERS="${MEG_TOKENS_NUM_WORKERS:-${SLURM_CPUS_PER_TASK:-1}}"

echo "started=$(date --iso-8601=seconds) job=${SLURM_JOB_ID:-local} host=$(hostname)"
echo "config=${CONFIG} stage=${STAGE} venv=${VENV} commit=${HEAD_COMMIT} coco_pipe=${COCO_HEAD}(${COCO_SRC})"

run_step() {
    local step="$1"
    echo "=== step=${step} started=$(date --iso-8601=seconds) ==="
    case "$step" in
        trial-tables)
            /usr/bin/time -v ${VENV}/bin/meg-tokens --config "$CONFIG" state-space trial-tables
            ;;
        pca)
            /usr/bin/time -v ${VENV}/bin/meg-tokens --config "$CONFIG" state-space pca
            ;;
        geometry)
            /usr/bin/time -v ${VENV}/bin/meg-tokens --config "$CONFIG" state-space geometry
            ;;
        *)
            echo "Unknown stage: ${step}" >&2
            exit 2
            ;;
    esac
    echo "=== step=${step} finished=$(date --iso-8601=seconds) ==="
}

if [ "$STAGE" = "all" ]; then
    run_step trial-tables
    run_step pca
    run_step geometry
else
    run_step "$STAGE"
fi

echo "finished=$(date --iso-8601=seconds)"
