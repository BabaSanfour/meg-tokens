"""Matplotlib cortical brain maps on the fsaverage inflated surface."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from matplotlib.axes import Axes
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from meg_tokens.reports import style

# Vertex coordinates, triangles, parcel index of each vertex (-1: none), sulcal depth.
SurfaceMesh = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
# Left and right hemisphere meshes.
CorticalSurfaces = tuple[SurfaceMesh, SurfaceMesh]
LOADING_CMAP = LinearSegmentedColormap.from_list("loading_div", ["#2a78d6", "#f0efec", "#e34948"])
# (hemisphere, medial) of each view, in drawing order.
VIEWS: tuple[tuple[Literal["lh", "rh"], bool], ...] = (
    ("lh", False),
    ("rh", False),
    ("lh", True),
    ("rh", True),
)


def load_fsaverage_surfaces(
    subjects_dir: str | Path,
    sources: Sequence[str],
    *,
    spacing: str = "oct6",
    parc: str = "HCPMMP1",
) -> CorticalSurfaces:
    """Load fsaverage inflated meshes, sulcal depth, and parcel vertex indices."""
    import mne

    kw = {"subjects_dir": subjects_dir, "verbose": False}
    src = mne.setup_source_space("fsaverage", spacing=spacing, add_dist=False, **kw)
    labels = mne.read_labels_from_annot("fsaverage", parc, **kw)
    src_idx = {str(name): i for i, name in enumerate(sources)}
    surf_dir = Path(subjects_dir) / "fsaverage" / "surf"
    meshes = []
    for i, hemi in enumerate(("lh", "rh")):
        rr = np.asarray(mne.read_surface(surf_dir / f"{hemi}.inflated")[0], float)
        sulc = np.asarray(mne.surface.read_curvature(surf_dir / f"{hemi}.sulc", binary=False))
        tris = np.asarray(src[i]["use_tris"], dtype=np.int32)
        reg = np.full(len(rr), -1, dtype=np.int32)
        for lb in labels:
            if lb.hemi == hemi and lb.name in src_idx:
                reg[lb.vertices] = src_idx[lb.name]
        meshes.append((rr, tris, reg, sulc))
    return meshes[0], meshes[1]


def top_signed(
    values: Sequence[float] | np.ndarray,
    *,
    top_fraction: float = 0.10,
    cmap: LinearSegmentedColormap = LOADING_CMAP,
) -> np.ndarray:
    """Map top ``top_fraction`` entries by ``|value|`` to diverging RGB (NaN elsewhere)."""
    vals = np.asarray(values, dtype=float)
    rgb = np.full((vals.size, 3), np.nan)
    finite = np.flatnonzero(np.isfinite(vals))
    if finite.size:
        n_top = min(finite.size, max(1, int(round(top_fraction * vals.size))))
        top = finite[np.argsort(-np.abs(vals[finite]), kind="mergesort")[:n_top]]
        lim = float(np.max(np.abs(vals[top])))
        if lim > 0.0:
            rgb[top] = cmap(Normalize(vmin=-lim, vmax=lim)(vals[top]))[:, :3]
    return rgb


def side_view(
    ax: Axes,
    surfaces: CorticalSurfaces,
    region_rgb: np.ndarray,
    hemi: Literal["lh", "rh"],
    *,
    medial: bool = False,
) -> PolyCollection:
    """Project one hemisphere, seen from its lateral or medial side, onto a 2D Axes."""
    fwd = np.array([1.0 if (hemi == "rh") != medial else -1.0, 0.0, 0.0])
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(up, fwd)
    rr, tris, reg, sulc = surfaces[0 if hemi == "lh" else 1]
    verts = rr[tris]
    normals = np.cross(verts[:, 1] - verts[:, 0], verts[:, 2] - verts[:, 0])
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    dot = (normals / np.where(norms > 0.0, norms, 1.0)) @ fwd
    shade = 0.6 + 0.4 * np.clip(np.abs(dot), 0.0, 1.0) ** 0.8
    # Sulci (positive sulcal depth) in darker grey than gyri.
    colors = np.where(sulc[tris].mean(1) > 0.0, 0.84, 0.93)[:, None].repeat(3, 1)
    tri_reg = reg[tris]
    known = np.flatnonzero(np.all(tri_reg >= 0, axis=1))
    if known.size:
        assigned = region_rgb[tri_reg[known, 0]]
        painted = np.all(np.isfinite(assigned), axis=1)
        colors[known[painted]] = assigned[painted]
    order = np.argsort((verts @ fwd).mean(axis=1))
    pc = PolyCollection(
        np.stack([verts @ right, verts @ up], axis=-1)[order],
        facecolors=np.clip(colors * shade[:, None], 0.0, 1.0)[order],
        edgecolors="none",
        antialiased=False,
        rasterized=True,
    )
    ax.add_collection(pc)
    ax.autoscale_view()
    ax.set_aspect("equal")
    ax.axis("off")
    return pc


def render_loading_views(
    axes: Sequence[Axes],
    surfaces: CorticalSurfaces,
    values: Sequence[float] | np.ndarray,
    *,
    top_fraction: float = 0.10,
) -> list[PolyCollection]:
    """Render the top-fraction signed loading map in each of VIEWS, one per Axes."""
    rgb = top_signed(values, top_fraction=top_fraction)
    return [
        side_view(ax, surfaces, rgb, hemi, medial=medial)
        for ax, (hemi, medial) in zip(axes, VIEWS, strict=True)
    ]


def render_surface_rows(
    fig,
    axes,
    rows: Sequence[tuple[str, pd.Series]],
    surfaces: CorticalSurfaces,
    sources: Sequence[str],
    label: str,
) -> None:
    """Render four cortical views per row with a common symmetric colour scale."""
    stems = pd.Index(sources).str.extract(r"^[LR]_(.+)_ROI-[lr]h$", expand=False)
    values = [
        vals.reindex(sources).fillna(pd.Series(vals.reindex(stems).to_numpy(), index=sources))
        for _, vals in rows
    ]
    colors = np.asarray(values, dtype=float)
    lim = np.max(np.abs(colors), where=np.isfinite(colors), initial=0.0) or 1.0
    scale = plt.cm.ScalarMappable(norm=Normalize(-lim, lim), cmap=LOADING_CMAP)
    for view_axes, (title, _), vals in zip(axes, rows, colors, strict=True):
        rgb = scale.to_rgba(vals)[..., :3]
        rgb[~np.isfinite(vals)] = np.nan
        for ax, (hemi, medial) in zip(view_axes, VIEWS, strict=True):
            side_view(ax, surfaces, rgb, hemi, medial=medial)
        view_axes[0].text(0, 0.5, title, ha="right", va="center", transform=view_axes[0].transAxes)
    fig.colorbar(scale, ax=axes.ravel().tolist(), label=label, shrink=0.65)


def save_surface_map(
    out: Path,
    stem: str,
    rows: Sequence[tuple[str, pd.Series]],
    surfaces: CorticalSurfaces,
    sources: Sequence[str],
    label: str,
) -> tuple[Path, Path]:
    """Create a multi-row cortical map figure and save as PDF and PNG."""
    with style.apply_paper_panel_style():
        fig, axes = style.figure_grid(len(rows), len(VIEWS), panel_height_in=0.62)
        render_surface_rows(fig, axes, rows, surfaces, sources, label)
        return style.save_panel(fig, out, stem)


__all__ = [
    "CorticalSurfaces",
    "LOADING_CMAP",
    "SurfaceMesh",
    "VIEWS",
    "load_fsaverage_surfaces",
    "render_loading_views",
    "render_surface_rows",
    "save_surface_map",
    "side_view",
    "top_signed",
]
