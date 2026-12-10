#!/bin/bash
# Time one A7 spatiotemporal cluster test (32 participants x 331 samples at 100 Hz x 180 pairs,
# adj_180, 10,000 permutations) on synthetic data; no derivative file is read:
#   sbatch scripts/state_space_cluster_timing.sh <fsaverage subjects_dir>
#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --job-name=state-space-cluster-timing
#SBATCH --cpus-per-task=6
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/state-space-cluster-timing-%j.out

set -euo pipefail
SUBJECTS_DIR="${1:?usage: sbatch scripts/state_space_cluster_timing.sh <subjects_dir>}"
VENV="${MEG_TOKENS_VENV:-./.venv}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
"${VENV}/bin/python" -B - "$SUBJECTS_DIR" "${SLURM_CPUS_PER_TASK:-1}" <<'PY'
import sys
import time

import mne
import numpy as np

from meg_tokens.analysis.adjacency import build_hcpmmp1_adjacency
from meg_tokens.analysis.lateralization import spatial_cluster_rows

subjects_dir, n_jobs = sys.argv[1], int(sys.argv[2])
names = [
    lb.name
    for lb in mne.read_labels_from_annot("fsaverage", "HCPMMP1", subjects_dir=subjects_dir)
    if lb.name.startswith(("L_", "R_"))
]
left = sorted(n for n in names if n.startswith("L_"))
sources = left + [f"R_{n[2:-7]}_ROI-rh" for n in left]
t0 = time.perf_counter()
_, adj_180, stems = build_hcpmmp1_adjacency(subjects_dir, sources)
print(f"adjacency_s={time.perf_counter() - t0:.1f} edges={adj_180.nnz // 2}")
rng = np.random.default_rng(0)
data = rng.standard_normal((32, 331, 180))
data[:, 150:200, :20] += 0.8
rows: list[dict] = []
t0 = time.perf_counter()
spatial_cluster_rows(
    rows, data, np.arange(331) / 100.0, {}, np.random.SeedSequence(0), n_jobs,
    adjacency=adj_180, space_labels=stems,
)
print(f"cluster_test_s={time.perf_counter() - t0:.1f} n_jobs={n_jobs} n_rows={len(rows)}")
PY
