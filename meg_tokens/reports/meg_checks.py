"""The report's MEG figures, drawn from the cohort's checks (``workflows/checks.py``, ``checks_group``).

    linenoise        ZapLine against a notch, around 60 and 120 Hz
    sensorspectra    clean spectra through the pipeline, and what each stream changes
    artifactlocked   averages locked to R peaks, blinks and saccades, per stream
    flicker          the token stream in the spectrum, before and after the evoked-response regression
    inversemethods   the inverse applied seven ways, on resolution, visual and motor measures
    deepleakage      how much of each deep structure's estimate is its own, per inverse

Lines are the median subject and shading the bootstrap 95 % CI of the median over subjects unless a
figure says otherwise; every number the report quotes is in the group files' sidecars, not computed here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Sequence

import h5py
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
import pandas as pd
from matplotlib.figure import Figure

from meg_tokens.core import ProjectConfig, WorkflowResult
from meg_tokens.io import DerivativeLayout, load_table, require_file, save_sidecar
from meg_tokens.meg.checks import INVERSE_VARIANTS, TONIC_MUSCLE_SUBJECTS
from meg_tokens.reports import style

FORMATS = (".pdf", ".png")
VERSION_COLORS = {"raw": style.INK_MUTED, "trunk": style.INK_SECONDARY, **style.STREAM_COLORS}
VERSION_LABELS = {"raw": "raw", "trunk": "no cleaning", **style.STREAM_LABELS}
VARIANT_LABELS = {"sLORETA@1": "sLORETA", "sLORETA@1/9": "sLORETA λ² 1/9", "dSPM@1": "dSPM", "dSPM@1/9": "dSPM λ² 1/9",
                  "eLORETA@1": "eLORETA", "MNE@1": "MNE", "LCMV": "LCMV"}
DEEP_GROUPS = {"accumbens": "Accumbens-area", "caudate": "Caudate", "putamen": "Putamen", "pallidum": "Pallidum",
               "thalamus": "Thalamus-Proper", "amygdala": "Amygdala", "hippocampus": "Hippocampus",
               "brainstem": "Brain-Stem", "cerebellum": "Cerebellum-Cortex"}


def _read(path: Path) -> dict[str, np.ndarray]:
    with h5py.File(path, "r") as handle:
        return {name: handle[name][:] for name in handle}


def _median_ci(values: np.ndarray, *, n_boot: int = 2000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Bootstrap 95 % confidence interval of the median over rows (subjects), per column.

    Every error bar in the figures is a 95 % CI: of the median where the text
    quotes the median subject, of the mean (t interval) where it quotes a mean.
    """
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        empty = np.full(values.shape[1:], np.nan)
        return empty, empty.copy()
    if len(values) == 1:
        return values[0].copy(), values[0].copy()
    rng = np.random.default_rng(seed)
    rows = rng.integers(0, len(values), size=(n_boot, len(values)))
    medians = np.nanmedian(values[rows], axis=1)
    return tuple(np.nanpercentile(medians, [2.5, 97.5], axis=0))


def _band(ax, x: np.ndarray, values: np.ndarray, color: str, **kw) -> None:
    """Median subject, band: bootstrap 95 % CI of the median."""
    ax.fill_between(x, *_median_ci(values), color=color, alpha=0.15, lw=0)
    ax.plot(x, np.nanmedian(values, axis=0), color=color, **kw)


def _finite_rows(values: np.ndarray) -> np.ndarray:
    """The subjects (rows) with a value everywhere: a subject without a version's windows is NaN."""
    return values[np.isfinite(values).all(axis=tuple(range(1, values.ndim)))]


def _ci95(values: np.ndarray) -> np.ndarray:
    """Half-width of the t 95 % confidence interval of the mean over rows, zero for a single row."""
    if len(values) < 2:
        return np.zeros(values.shape[1:])
    return stats.t.ppf(0.975, len(values) - 1) * values.std(axis=0, ddof=1) / np.sqrt(len(values))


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
    subjects = [s.decode() for s in cleaning["subjects"]]
    nine = np.isin(subjects, TONIC_MUSCLE_SUBJECTS)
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


def plot_flicker(flicker: dict[str, np.ndarray]) -> Figure:
    """A: power before the press (tokens every 200 ms) over before the first token, mean and 95 % CI over subjects;
    B: at the token rate and its harmonics, above the bins 2 Hz either side, mean and 95 % CI. Line style
    carries the version, so colour stays free for the streams."""
    freqs = flicker["freqs"]
    versions = {"original": (style.INK_MUTED, "-", "band power as computed"),
                "regression": (style.INK, "-", "task responses regressed out"),
                "crossfit": (style.INK_SECONDARY, (0, (3, 2)), "regressed, fitted on other trials")}
    harmonics = (5.0, 10.0, 15.0, 20.0)

    def percent(log_ratio):
        return 100 * (10 ** log_ratio - 1)

    with style.apply_publication_style():
        fig, axes = style.figure_grid(2, 2, panel_height_in=2.6)
        shown = (freqs >= 2) & (freqs <= 30)
        for col, stream in enumerate(style.STREAM_ORDER):
            ax = axes[0, col]
            for h in harmonics:
                ax.axvline(h, color=style.INK_MUTED, lw=0.6, ls=":", zorder=0)
            ax.axhline(0, color=style.INK_MUTED, lw=0.8, zorder=0)
            for version, (color, ls, label) in versions.items():
                data = _finite_rows(flicker[f"{version}_{stream}"])
                if not len(data):
                    continue
                mean, ci = data.mean(axis=0), _ci95(data)
                ax.fill_between(freqs[shown], percent(mean - ci)[shown], percent(mean + ci)[shown], color=color,
                                alpha=0.15, lw=0)
                ax.plot(freqs[shown], percent(mean)[shown], color=color, ls=ls, label=label)
            ax.set_title(f"{style.STREAM_LABELS[stream]} stream")
            ax.set_xlabel("frequency (Hz)")
            ax.set_ylabel("power, tokens vs none (%)")
            ax = axes[1, col]
            ax.axhline(0, color=style.INK_MUTED, lw=0.8, zorder=0)
            for offset, (version, (color, ls, label)) in zip((-0.25, 0.0, 0.25), versions.items()):
                data = _finite_rows(flicker[f"{version}_{stream}"])
                if not len(data):
                    continue
                for i, h in enumerate(harmonics):
                    at = np.argmin(np.abs(freqs - h))
                    side = [np.argmin(np.abs(freqs - (h - 2))), np.argmin(np.abs(freqs - (h + 2)))]
                    excess = data[:, at] - data[:, side].mean(axis=1)
                    mean, ci = excess.mean(), _ci95(excess[:, np.newaxis])[0]
                    ax.errorbar(i + offset, percent(mean), yerr=[[percent(mean) - percent(mean - ci)],
                                                                 [percent(mean + ci) - percent(mean)]],
                                fmt="o", color=color, mfc=color if ls == "-" else "white", mew=1.4, capsize=0)
            ax.set_xticks(range(len(harmonics)), [f"{h:.0f} Hz" for h in harmonics])
            ax.set_ylabel("above neighbours (%)")
            ax.set_xlabel("token rate and harmonics")
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
        style.panel_label(axes[0, 0], "A")
        style.panel_label(axes[1, 0], "B")
    return fig


def _subject_means(table: pd.DataFrame) -> pd.DataFrame:
    numeric = [c for c in table.columns if c not in {"subject", "condition", "run", "stream", "variant"}]
    return table.groupby(["stream", "variant", "subject"])[numeric].mean().reset_index()


def plot_inverse_methods(table: pd.DataFrame) -> Figure:
    """Seven measures, the seven variants side by side, median subject and its bootstrap 95 % CI, both streams; the kept variant
    shaded, the arrow in each title the better direction, chance dashed on the visual measure."""
    subjects = _subject_means(table)
    chance = float(subjects.loc[subjects.variant == "sLORETA@1", "occipital_chance"].median())
    measures = {"psf_peak_err_mm": ("PSF peak error (mm)", "↓"), "psf_sd_ext_mm": ("PSF spread (mm)", "↓"),
                "ctf_peak_err_mm": ("CTF peak error (mm)", "↓"), "ctf_sd_ext_mm": ("CTF spread (mm)", "↓"),
                "visual_share": ("go cue: occipital share", "↑"), "motor_beta_li": ("pre-press beta lat.", "↑"),
                "motor_field_li": ("press-field lat.", "↑")}
    with style.apply_publication_style():
        fig, axes = style.figure_grid(2, 4, panel_height_in=2.7)
        for ax, (measure, (title, arrow)) in zip(axes.flat, measures.items()):
            ax.axvspan(-0.5, 0.5, color=style.INK_MUTED, alpha=0.12, lw=0, zorder=0)
            if measure == "visual_share":
                ax.axhline(chance, color=style.INK_SECONDARY, lw=0.8, ls=(0, (3, 2)), zorder=0)
            for stream, offset in zip(style.STREAM_ORDER, (-0.15, 0.15)):
                data = subjects[subjects.stream == stream]
                for i, variant in enumerate(INVERSE_VARIANTS):
                    values = data.loc[data.variant == variant, measure].dropna()
                    if values.empty:
                        continue
                    mid = float(np.median(values))
                    low, high = (float(v[0]) for v in _median_ci(values.to_numpy()[:, np.newaxis]))
                    ax.errorbar(i + offset, mid, yerr=[[mid - low], [high - mid]], fmt="o", ms=4, capsize=0,
                                color=style.STREAM_COLORS[stream], label=style.STREAM_LABELS[stream] if i == 0 else None)
            ax.set_xticks(range(len(INVERSE_VARIANTS)), [VARIANT_LABELS[v] for v in INVERSE_VARIANTS], rotation=60,
                          ha="right", rotation_mode="anchor")
            ax.set_title(f"{title} {arrow}", fontsize=10, fontweight="normal")
        axes.flat[-1].axis("off")
        axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(), loc="center", frameon=False)
    return fig


def plot_deep_leakage(table: pd.DataFrame) -> Figure:
    """Each deep structure's own share of its estimate (both sides pooled), median subject, per variant and
    stream; values in the cells, grey on a log scale."""
    subjects = _subject_means(table)
    with style.apply_publication_style():
        fig, axes = style.figure_grid(1, 2, panel_height_in=3.2)
        for ax, stream in zip(axes.flat, style.STREAM_ORDER):
            data = subjects[subjects.stream == stream]
            grid = np.zeros((len(DEEP_GROUPS), len(INVERSE_VARIANTS)))
            for r, aseg in enumerate(DEEP_GROUPS.values()):
                columns = [c for c in data.columns if c.startswith("own:") and c.endswith(aseg)]
                for c, variant in enumerate(INVERSE_VARIANTS):
                    grid[r, c] = 100 * np.nanmedian(data.loc[data.variant == variant, columns].mean(axis=1))
            ax.imshow(np.log10(np.clip(grid, 0.05, 100)), cmap="Greys", vmin=-1.3, vmax=2, aspect="auto")
            for (r, c), value in np.ndenumerate(grid):
                ax.text(c, r, f"{value:.1f}" if value < 10 else f"{value:.0f}", ha="center", va="center",
                        fontsize=style.DENSE_PT, color="white" if value > 8 else style.INK)
            ax.set_xticks(range(len(INVERSE_VARIANTS)), [VARIANT_LABELS[v].replace(" λ²", "\nλ²") for v in INVERSE_VARIANTS],
                          rotation=90)
            ax.set_yticks(range(len(DEEP_GROUPS)), list(DEEP_GROUPS))
            ax.set_title(f"{style.STREAM_LABELS[stream]} stream: own share of the estimate (%)", fontsize=10,
                         fontweight="normal")
            for spine in ax.spines.values():
                spine.set_visible(False)
    return fig


FIGURES: dict[str, tuple[str, Callable]] = {
    "linenoise": ("cleaning", plot_line_noise),
    "sensorspectra": ("cleaning", plot_sensor_spectra),
    "artifactlocked": ("cleaning", plot_artifact_locked),
    "flicker": ("flicker", plot_flicker),
    "inversemethods": ("inverses", plot_inverse_methods),
    "deepleakage": ("inverses", plot_deep_leakage),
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
        extension = ".tsv" if check == "inverses" else ".h5"
        source = require_file(layout.checks(subject="group", check=check, extension=extension),
                              purpose=f"the cohort's {check} checks; run `analyze checks` first")
        if check not in loaded:
            loaded[check] = load_table(source) if extension == ".tsv" else _read(source)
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


__all__ = ["FIGURES", "plot_line_noise", "plot_sensor_spectra", "plot_artifact_locked", "plot_flicker",
           "plot_inverse_methods", "plot_deep_leakage", "render_checks"]
