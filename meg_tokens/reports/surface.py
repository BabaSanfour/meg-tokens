"""Matplotlib cortical surface brain-map renderer on fsaverage."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from matplotlib.axes import Axes
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np

SurfaceMesh = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]
LOADING_CMAP = LinearSegmentedColormap.from_list("loading_div", ["#2a78d6", "#f0efec", "#e34948"])
BARE_CORTEX_RGB = np.array([0.90, 0.90, 0.89], dtype=float)


@dataclass(frozen=True)
class CorticalSurfaces:
    """Left and right cortical surface meshes for dorsal (white) and side (inflated) views."""

    white: tuple[SurfaceMesh, SurfaceMesh]
    inflated: tuple[SurfaceMesh, SurfaceMesh]


def load_fsaverage_surfaces(
    subjects_dir: str | Path,
    sources: Sequence[str],
    *,
    spacing: str = "oct6",
    parc: str = "HCPMMP1",
) -> CorticalSurfaces:
    """Load fsaverage white/inflated meshes, sulcal depth, and parcel vertex indices."""
    import mne

    kw = {"subjects_dir": subjects_dir, "verbose": False}
    src = mne.setup_source_space("fsaverage", spacing=spacing, add_dist=False, **kw)
    labels = mne.read_labels_from_annot("fsaverage", parc, **kw)
    src_idx = {str(name): i for i, name in enumerate(sources)}
    surf_dir = Path(subjects_dir) / "fsaverage" / "surf"
    white, infl = [], []
    for i, hemi in enumerate(("lh", "rh")):
        rr_w = np.asarray(mne.read_surface(surf_dir / f"{hemi}.white")[0], float)
        rr_i = np.asarray(mne.read_surface(surf_dir / f"{hemi}.inflated")[0], float)
        sulc = np.asarray(mne.surface.read_curvature(surf_dir / f"{hemi}.sulc", binary=False))
        tris = np.asarray(src[i]["use_tris"], dtype=np.int32)
        reg = np.full(len(rr_w), -1, dtype=np.int32)
        for lb in labels:
            if lb.hemi == hemi and lb.name in src_idx:
                reg[lb.vertices] = src_idx[lb.name]
        white.append((rr_w, tris, reg, None))
        infl.append((rr_i, tris, reg, sulc))
    return CorticalSurfaces((white[0], white[1]), (infl[0], infl[1]))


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


def surface_view(
    ax: Axes,
    surfaces: CorticalSurfaces | Sequence[SurfaceMesh],
    region_rgb: np.ndarray,
    forward: Sequence[float] = (0.0, 0.0, 1.0),
    up: Sequence[float] = (0.0, 1.0, 0.0),
    *,
    hemis: Sequence[int] = (0, 1),
    inflated: bool = False,
) -> PolyCollection:
    """Project cortical surface triangles onto a 2D matplotlib Axes."""
    if isinstance(surfaces, CorticalSurfaces):
        surfaces = surfaces.inflated if inflated else surfaces.white
    fwd = np.asarray(forward, float) / np.linalg.norm(forward)
    up_v = np.asarray(up, float) - np.dot(up, fwd) * fwd
    up_v = up_v / np.linalg.norm(up_v)
    right = np.cross(up_v, fwd)
    a, b, exp = (0.6, 0.4, 0.8) if inflated else (0.5, 0.5, 0.7)
    polys_l, colors_l, depth_l = [], [], []
    for h_idx in hemis:
        rr, tris, reg, sulc = surfaces[h_idx]
        verts = rr[tris]
        normals = np.cross(verts[:, 1] - verts[:, 0], verts[:, 2] - verts[:, 0])
        norms = np.linalg.norm(normals, axis=1, keepdims=True)
        dot = (normals / np.where(norms > 0.0, norms, 1.0)) @ fwd
        shade = a + b * np.clip(np.abs(dot) if inflated else dot, 0.0, 1.0) ** exp
        if inflated and sulc is not None:
            colors = np.where(sulc[tris].mean(1) > 0.0, 0.84, 0.93)[:, None].repeat(3, 1)
        else:
            colors = np.broadcast_to(BARE_CORTEX_RGB, (len(tris), 3)).copy()
        tri_reg = reg[tris]
        known = np.flatnonzero(np.all(tri_reg >= 0, axis=1))
        if known.size:
            assigned = region_rgb[tri_reg[known, 0]]
            painted = np.all(np.isfinite(assigned), axis=1)
            colors[known[painted]] = assigned[painted]
        colors_l.append(np.clip(colors * shade[:, None], 0.0, 1.0))
        polys_l.append(np.stack([verts @ right, verts @ up_v], axis=-1))
        depth_l.append((verts @ fwd).mean(axis=1))
    order = np.argsort(np.concatenate(depth_l))
    pc = PolyCollection(
        np.concatenate(polys_l)[order],
        facecolors=np.concatenate(colors_l)[order],
        edgecolors="none",
        antialiased=False,
        rasterized=True,
    )
    ax.add_collection(pc)
    ax.autoscale_view()
    ax.set_aspect("equal")
    ax.axis("off")
    return pc


def side_view(
    ax: Axes,
    surfaces: CorticalSurfaces | Sequence[SurfaceMesh],
    region_rgb: np.ndarray,
    hemi: Literal["lh", "rh"],
    *,
    medial: bool = False,
) -> PolyCollection:
    """Render one lateral or medial hemisphere view on inflated cortical surfaces."""
    towards = 1.0 if (hemi == "rh") != medial else -1.0
    return surface_view(
        ax,
        surfaces,
        region_rgb,
        (towards, 0.0, 0.0),
        (0.0, 0.0, 1.0),
        hemis=(0 if hemi == "lh" else 1,),
        inflated=True,
    )


def render_loading_views(
    axes: Sequence[Axes],
    surfaces: CorticalSurfaces,
    values: Sequence[float] | np.ndarray,
    *,
    top_fraction: float = 0.10,
    title: str | None = None,
) -> list[PolyCollection]:
    """Render dorsal, LH/RH lateral, and LH/RH medial top-fraction signed loading maps."""
    rgb = top_signed(values, top_fraction=top_fraction)
    pcs = [surface_view(axes[0], surfaces, rgb)] + [
        side_view(axes[i], surfaces, rgb, h, medial=m)
        for i, (h, m) in enumerate((("lh", False), ("rh", False), ("lh", True), ("rh", True)), 1)
    ]
    if title:
        axes[0].set_title(title)
    return pcs


__all__ = [
    "BARE_CORTEX_RGB",
    "CorticalSurfaces",
    "LOADING_CMAP",
    "SurfaceMesh",
    "load_fsaverage_surfaces",
    "render_loading_views",
    "side_view",
    "surface_view",
    "top_signed",
]
