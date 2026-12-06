#!/bin/bash
# Stage 2 and Stage 2b: rebuild the trial features and the whole
# characterization battery from the staged behavioral logs.
#
#   sbatch scripts/behavior_analyze.sh
#
#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --job-name=behavior-analyze
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --output=logs/behavior-analyze-%j.out
set -euo pipefail
cd "$HOME/meg-tokens"
echo "node: $(hostname)"

# Verify the shared filesystem mount is readable before running.
GUARD="$HOME/meg-tokens/meg_tokens/behavior/trials.py"
if [ ! -r "$GUARD" ]; then
    echo "FATAL: cannot read $GUARD on $(hostname) -- Lustre mount is broken"
    exit 1
fi
echo "filesystem check: OK"

./.venv/bin/meg-tokens --config tokens.toml behavior analyze
echo "--- analyze done ---"
./.venv/bin/meg-tokens --config tokens.toml behavior characterization
echo "DONE"
