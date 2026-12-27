"""Cortical maps of parcel values, drawn with the surface plots of coco-pipe."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from coco_pipe.viz.surface import CORTICAL_VIEWS, CorticalSurfaces, plot_cortical_maps
import numpy as np
import pandas as pd

from meg_tokens.reports import style


def parcel_values(values: pd.Series, sources: Sequence[str]) -> np.ndarray:
    """Value of every parcel (NaN: no value).

    Values are named by parcel, or by parcel pair and then shown on both hemispheres.
    """
    stems = pd.Index(sources).str.extract(r"^[LR]_(.+)_ROI-[lr]h$", expand=False)
    by_pair = pd.Series(values.reindex(stems).to_numpy(), index=sources)
    return values.reindex(sources).fillna(by_pair).to_numpy(dtype=float)


def plot_parcel_maps(
    axes: np.ndarray,
    rows: Mapping[str, pd.Series],
    surfaces: CorticalSurfaces,
    sources: Sequence[str],
    label: str,
) -> None:
    """Four cortical views per row of ``axes``, all rows on one symmetric colour scale."""
    plot_cortical_maps(
        {name: parcel_values(values, sources) for name, values in rows.items()},
        surfaces,
        cmap=style.LOADING_CMAP,
        colorbar_label=label,
        axes=axes,
    )


def save_surface_map(
    out: Path,
    stem: str,
    rows: Mapping[str, pd.Series],
    surfaces: CorticalSurfaces,
    sources: Sequence[str],
    label: str,
) -> tuple[Path, Path]:
    """Create a multi-row cortical map figure and save as PDF and PNG."""
    with style.meg_style():
        fig, axes = style.figure_grid(
            len(rows), len(CORTICAL_VIEWS), width=4.7, panel_height_in=0.62
        )
        plot_parcel_maps(axes, rows, surfaces, sources, label)
        return style.save_panel(fig, out, stem)


__all__ = ["parcel_values", "plot_parcel_maps", "save_surface_map"]
