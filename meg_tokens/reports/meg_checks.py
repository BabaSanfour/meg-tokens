"""The report's MEG figures, drawn from the cohort's checks (``workflows/checks.py``, ``checks_group``).

    linenoise        ZapLine against a notch, around 60 and 120 Hz
    sensorspectra    clean spectra through the pipeline, and what each stream changes
    artifactlocked   averages locked to R peaks, blinks and saccades, per stream

Lines are the median subject and shading the bootstrap 95 % CI of the median over subjects; every number
the report quotes comes from the group file's sidecar.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Sequence

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from meg_tokens.core import ProjectConfig, WorkflowResult
from meg_tokens.io import DerivativeLayout, require_file, save_sidecar
from meg_tokens.meg.checks import tonic_muscle_mask
from meg_tokens.reports import style

FORMATS = (".pdf", ".png")
VERSION_COLORS = {"raw": style.INK_MUTED, "trunk": style.INK_SECONDARY, **style.STREAM_COLORS}
VERSION_LABELS = {"raw": "raw", "trunk": "no cleaning", **style.STREAM_LABELS}


def _band(ax, x: np.ndarray, values: np.ndarray, color: str, *, n_boot: int = 2000, seed: int = 0, **kw) -> None:
    """Median subject and bootstrap 95 % CI of the median over rows (subjects)."""
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        lo = hi = np.full(arr.shape[1:], np.nan)
    elif len(arr) == 1:
        lo = hi = arr[0]
    else:
        rows = np.random.default_rng(seed).integers(0, len(arr), size=(n_boot, len(arr)))
        lo, hi = np.nanpercentile(np.nanmedian(arr[rows], axis=1), [2.5, 97.5], axis=0)
    ax.fill_between(x, lo, hi, color=color, alpha=0.15, lw=0)
    ax.plot(x, np.nanmedian(arr, axis=0), color=color, **kw)


def _db(log10_power: np.ndarray) -> np.ndarray:
    """log10 T²/Hz as dB re 1 fT²/Hz."""
    return 10 * log10_power + 300


def plot_line_noise(cleaning: dict[str, np.ndarray]) -> Figure:
    """The median magnetometer around 60 and 120 Hz: raw, after ZapLine, after MNE's default notch."""
    freqs = cleaning["line_freqs"]
    versions = {"raw": (style.INK_MUTED, "-", "raw"), "notch": (style.INK_SECONDARY, (0, (3, 2)), "MNE notch"),
                "zapline": (style.INK, "-", "ZapLine")}
    with style.apply_publication_style():
        fig, axes = style.figure_grid(1, 2, panel_height_in=2.6)
        for ax, centre in zip(axes.flat, (60.0, 120.0)):
            shown = np.abs(freqs - centre) <= 4
            for version, (color, ls, label) in versions.items():
                _band(ax, freqs[shown], _db(cleaning[f"line_{version}"])[:, shown], color, ls=ls, label=label)
            ax.set_title(f"{centre:.0f} Hz")
            ax.set_xlabel("frequency (Hz)")
            ax.set_ylabel("power (dB re 1 fT²/Hz)")
        axes[0, 0].legend(loc="lower left", frameon=False)
    return fig


def plot_sensor_spectra(cleaning: dict[str, np.ndarray]) -> Figure:
    """A: clean spectra on the median magnetometer and the occipital rim, raw to each stream; B: each stream
    minus the trunk, the nine with tonic neck muscle against the other 23."""
    freqs = cleaning["freqs"]
    nine = tonic_muscle_mask(freqs, cleaning["trunk_rim"], cleaning["trunk_median"])
    with style.apply_publication_style():
        fig, axes = style.figure_grid(2, 2, panel_height_in=2.7)
        for col, place in enumerate(("median", "rim")):
            ax = axes[0, col]
            for version in ("raw", "trunk", *style.STREAM_ORDER):
                _band(ax, freqs, _db(cleaning[f"{version}_{place}"]), VERSION_COLORS[version],
                      ls=(0, (3, 2)) if version == "raw" else "-", label=VERSION_LABELS[version])
            ax.set_xscale("log")
            ax.set_title("median magnetometer" if place == "median" else "occipital rim (16 sensors)")
            ax.set_ylabel("power (dB re 1 fT²/Hz)")
            ax.set_xlabel("frequency (Hz)")
            ax = axes[1, col]
            ax.axhline(0, color=style.INK_MUTED, lw=0.8, zorder=0)
            for stream in style.STREAM_ORDER:
                change = 10 * (cleaning[f"{stream}_{place}"] - cleaning[f"trunk_{place}"])
                for group, ls, label in ((~nine, "-", "the other 23"), (nine, (0, (3, 2)), "the nine with tonic muscle")):
                    if not group.any():
                        continue
                    ax.plot(freqs, np.median(change[group], axis=0), color=style.STREAM_COLORS[stream], ls=ls,
                            label=f"{style.STREAM_LABELS[stream]}, {label}")
            ax.set_xscale("log")
            ax.set_ylabel("stream − no cleaning (dB)")
            ax.set_xlabel("frequency (Hz)")
        axes[0, 1].legend(loc="upper right", frameon=False)
        fig.legend(*axes[1, 0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False)
        style.panel_label(axes[0, 0], "A", offset_points=(-44.0, 12.0))
        style.panel_label(axes[1, 0], "B", offset_points=(-44.0, 12.0))
    return fig


def plot_artifact_locked(cleaning: dict[str, np.ndarray]) -> Figure:
    """Averages locked to each artifact over random-time averages rescaled to the same count, per stream."""
    times = cleaning["locked_times"]
    titles = {"ecg": "heartbeat", "blink": "blinks", "saccade_positive": "saccades, +hEOG",
              "saccade_negative": "saccades, −hEOG"}
    with style.apply_publication_style():
        fig, axes = style.figure_grid(2, 2, panel_height_in=2.3)
        for ax, (kind, title) in zip(axes.flat, titles.items()):
            ax.axhline(0, color=style.INK_MUTED, lw=0.8, zorder=0)
            ax.axvline(0, color=style.INK_MUTED, lw=0.6, ls=":", zorder=0)
            for version in ("trunk", *style.STREAM_ORDER):
                _band(ax, times, cleaning[f"locked_{kind}_{version}"], VERSION_COLORS[version], label=VERSION_LABELS[version])
            ax.set_title(title)
            ax.set_xlabel("time from event (s)")
            ax.set_ylabel("over random times (dB)")
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
    return fig


FIGURES: dict[str, tuple[str, Callable]] = {
    "linenoise": ("cleaning", plot_line_noise),
    "sensorspectra": ("cleaning", plot_sensor_spectra),
    "artifactlocked": ("cleaning", plot_artifact_locked),
}


def render_checks(
    project: ProjectConfig, *, figures: Sequence[str] = tuple(FIGURES), output_root: Optional[str | Path] = None,
) -> WorkflowResult:
    """The report's MEG figures from the cohort's checks, under ``sub-group/fig`` beside the behavioural ones."""
    layout = DerivativeLayout(project.bids_root, task=project.task)
    destination = DerivativeLayout(output_root or project.bids_root, task=project.task)
    inputs, outputs, loaded = [], [], {}
    for view in figures:
        check, plot = FIGURES[view]
        source = require_file(layout.checks(subject="group", check=check, extension=".h5"),
                              purpose=f"the cohort's {check} checks; run `analyze checks` first")
        if check not in loaded:
            with h5py.File(source, "r") as handle:
                loaded[check] = {name: handle[name][:] for name in handle}
        figure = plot(loaded[check])
        written = []
        for fmt in FORMATS:
            target = destination.checks_figure(view=view, extension=fmt)
            target.parent.mkdir(parents=True, exist_ok=True)
            figure.savefig(target, dpi=style.SAVEFIG_DPI)
            written.append(target)
        plt.close(figure)
        save_sidecar(written[0], {"stage": "checks_report", "figure": view, "source": str(source),
                                  "formats": list(FORMATS), "dpi": style.SAVEFIG_DPI})
        inputs.append(source)
        outputs.extend(written)
    return WorkflowResult(stage="checks_report", inputs=tuple(dict.fromkeys(inputs)), outputs=tuple(outputs),
                          settings={"figures": list(figures)})
