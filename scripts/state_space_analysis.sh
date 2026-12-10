#!/bin/bash
# Run state-space analyses and panels via sbatch from a clean checkout (never on a login node):
#   EXPECTED_COMMIT=<meg-sha> COCO_PIPE_EXPECTED_COMMIT=<coco-sha> \
#     sbatch scripts/state_space_analysis.sh <config.toml> [all|pr-a|panels-a] [args...]
# PR-B (needs PR-A on the same cells; give it more memory and time on the command line):
#     sbatch --mem=96G --time=24:00:00 scripts/state_space_analysis.sh <config.toml> \
#         [all-b|pr-b|panels-b] [args...]
#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --job-name=state-space-analysis
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/state-space-analysis-%j.out

set -euo pipefail
CONFIG="${1:?usage: sbatch scripts/state_space_analysis.sh <config.toml> <stage>}"
STAGE="${2:-all}"
EXTRA=()
[ "$#" -le 2 ] || EXTRA=("${@:3}")
VENV="${MEG_TOKENS_VENV:-./.venv}"
EXPECTED_COMMIT="${EXPECTED_COMMIT:?set EXPECTED_COMMIT to the meg-tokens commit hash}"
COCO_PIPE_EXPECTED_COMMIT="${COCO_PIPE_EXPECTED_COMMIT:?set COCO_PIPE_EXPECTED_COMMIT hash}"
if [ ! -x "${VENV}/bin/python" ]; then
    echo "ERROR: venv python not found or not executable: ${VENV}/bin/python" >&2
    exit 1
fi
if [[ ! "$STAGE" =~ ^(pr-a|panels-a|all|pr-b|panels-b|all-b)$ ]]; then
    echo "Unknown stage: $STAGE" >&2
    exit 2
fi
PROV_OUT="$("${VENV}/bin/python" -B -P - "$EXPECTED_COMMIT" "$COCO_PIPE_EXPECTED_COMMIT" \
    "$CONFIG" ${EXTRA[@]+"${EXTRA[@]}"} <<'PY'
import argparse
import re
import sys

from meg_tokens.core import constants as const
from meg_tokens.core.settings import StateSpaceAnalysisConfig
from meg_tokens.io.provenance import REPO_ROOT, runtime_provenance

meg = runtime_provenance(packages=("coco-pipe",))
if meg["git_commit"] != sys.argv[1]:
    raise SystemExit(f"ERROR: meg-tokens commit ({meg['git_commit']}) != {sys.argv[1]}")
if meg.get("git_dirty") is not False:
    raise SystemExit(f"ERROR: expected clean git tree, got git_dirty={meg.get('git_dirty')!r}")
ver = str(meg["versions"].get("coco-pipe"))
m = re.search(r"\(git ([0-9a-f]{40})\)", ver)
if not m or m.group(1) != sys.argv[2]:
    raise SystemExit(f"ERROR: coco-pipe version mismatch: {ver!r} (expected {sys.argv[2]})")
cfg = StateSpaceAnalysisConfig.from_toml(sys.argv[3])
ap = argparse.ArgumentParser(add_help=False)
ap.add_argument("--cell", nargs="+")
ap.add_argument("--shift-s", type=float)
for opt in ("--analysis-root", "--state-space-root"):
    ap.add_argument(opt)
ns, _ = ap.parse_known_args(sys.argv[4:])
shift_s = cfg.shift_s if ns.shift_s is None else ns.shift_s
cells = list(dict.fromkeys(ns.cell or cfg.cells))
full_cells = [cell for cell in cells if cell in const.FULL_STATE_SPACE_CELLS]
rs = int(shift_s == 0.0 and bool(full_cells))
print(REPO_ROOT, f"commit={meg['git_commit']} coco_pipe={m.group(1)}", sep="\n")
print(ns.analysis_root or "", ns.state_space_root or "", rs,
      " ".join(cells if shift_s == 0.0 else full_cells), sep="\n")
PY
)"
{
    IFS= read -r REPO_ROOT
    IFS= read -r COMMIT_SUMMARY
    IFS= read -r ANALYSIS_ROOT
    IFS= read -r STATE_SPACE_ROOT
    IFS= read -r RUN_SHIFT
    read -r -a CELLS
} <<< "$PROV_OUT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg
N_JOBS="${SLURM_CPUS_PER_TASK:-1}"
echo "started=$(date -Iseconds) job=${SLURM_JOB_ID:-local} host=$(hostname)"
echo "config=${CONFIG} stage=${STAGE} venv=${VENV} n_jobs=${N_JOBS} ${COMMIT_SUMMARY}"
PANEL_ARGS=(--config "$CONFIG" --cells "${CELLS[@]}")
[ -z "$ANALYSIS_ROOT" ] || PANEL_ARGS+=(--analysis-root "$ANALYSIS_ROOT")
[ -z "$STATE_SPACE_ROOT" ] || PANEL_ARGS+=(--state-space-root "$STATE_SPACE_ROOT")
run_analyze() {
    local stage="$1"
    shift
    echo "=== stage=${stage}${1:+ $*} started=$(date -Iseconds) ==="
    /usr/bin/time -v "${VENV}/bin/meg-tokens" --config "$CONFIG" state-space analyze \
        --stage "$stage" --n-jobs "$N_JOBS" ${EXTRA[@]+"${EXTRA[@]}"} ${@+"$@"}
}
ANALYZE_STAGE=""
case "$STAGE" in
    pr-a|all) ANALYZE_STAGE=pr-a ;;
    pr-b|all-b) ANALYZE_STAGE=pr-b ;;
esac
if [ -n "$ANALYZE_STAGE" ]; then
    run_analyze "$ANALYZE_STAGE"
    if [ "${SKIP_COMMIT_SHIFT:-0}" != "1" ] && [ "$RUN_SHIFT" = "1" ]; then
        run_analyze "$ANALYZE_STAGE" --shift-s 0.1
    fi
fi
if [ "$STAGE" = "panels-a" ]; then
    echo "=== stage=panels-a started=$(date -Iseconds) ==="
    /usr/bin/time -v "${VENV}/bin/python" \
        "${REPO_ROOT}/scripts/state_space_panels_a.py" \
        --config "$CONFIG" ${EXTRA[@]+"${EXTRA[@]}"}
elif [ "$STAGE" = "all" ] && [ "${SKIP_PANELS:-0}" != "1" ]; then
    echo "=== stage=panels-a started=$(date -Iseconds) ==="
    /usr/bin/time -v "${VENV}/bin/python" \
        "${REPO_ROOT}/scripts/state_space_panels_a.py" "${PANEL_ARGS[@]}"
fi
if [ "$STAGE" = "panels-b" ] || { [ "$STAGE" = "all-b" ] && [ "${SKIP_PANELS:-0}" != "1" ]; }; then
    echo "=== stage=panels-b started=$(date -Iseconds) ==="
    /usr/bin/time -v "${VENV}/bin/python" \
        "${REPO_ROOT}/scripts/state_space_panels_b.py" --config "$CONFIG"
fi
echo "finished=$(date -Iseconds)"
