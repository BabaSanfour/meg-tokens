"""HCP-MMP1 parcel adjacency on fsaverage for cluster tests over parcels."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import mne
import numpy as np
from scipy import sparse


def build_hcpmmp1_adjacency(
    subjects_dir: str | Path, sources: Sequence[str]
) -> tuple[sparse.csr_array, sparse.csr_array, list[str]]:
    """Return ``adj_360`` in ``sources`` order, ``adj_180`` over left/right pairs, pair stems.

    ``sources`` lists the 180 left parcels then the 180 right parcels in the same stem order
    (``L_<stem>_ROI-lh`` at ``i``, ``R_<stem>_ROI-rh`` at ``i + 180``), as in the Step 2 files.
    """
    kw = {"subjects_dir": subjects_dir, "verbose": False}
    labels = {lb.name: lb for lb in mne.read_labels_from_annot("fsaverage", "HCPMMP1", **kw)}
    src = mne.setup_source_space("fsaverage", spacing="ico7", add_dist=False, **kw)
    adj_360 = sparse.csr_array(mne.label_adjacency([labels[s] for s in sources], src))
    n_pair = len(sources) // 2
    stems = [s.split("_")[1] for s in sources]
    if stems[:n_pair] != stems[n_pair:] or not all(s.startswith("L_") for s in sources[:n_pair]):
        raise ValueError("sources must list left parcels then right parcels in one stem order")
    adj_180 = sparse.csr_array(
        (adj_360[:n_pair, :n_pair] + adj_360[n_pair:, n_pair:]) > 0, dtype=np.int8
    )
    return adj_360, adj_180, stems[:n_pair]


__all__ = ["build_hcpmmp1_adjacency"]
