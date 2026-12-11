"""Band power in source space, from the continuous cleaned recordings. Specification and
rationale: ``docs/meg.md`` (Decisions, Band power).

    Raw.filter -> Raw.apply_hilbert                     (sensors, per band, whole run)
    -> inverse or beamformer matrix (sources x sensors)   (built once per run)
    -> |W z|^2: cortex normal component; deep x, y, z summed
    -> mean over each region's and structure's sources, or the fsaverage morph
    -> each lock's kept epochs cut from the run

The inverse is linear, so the analytic signal filtered and transformed on the
sensors is the analytic signal of every source. Filtering the whole run gives
every trial the full span of the filter; samples within half a filter length
of the recording's ends or of a flux jump are invalid.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

from coco_pipe.io import DataContainer
import mne
import numpy as np
from scipy import signal, sparse

from meg_tokens.core.constants import (
    BANDS,
    FSAVERAGE_SPACE,
    LATERALIZATION_DECIMATE_FACTOR,
    PARCELLATION,
    WINDOWS,
)
from meg_tokens.meg.sources import SPACING, VOLUME_LABELS

# Transition widths below and above each band, in Hz. A zero-phase FIR is down
# 6 dB half a transition outside the band (θ 4.5–8.5, α 8.5–14, β 15–26,
# γ 28–61, high γ 59–92.5 Hz), so θ and α meet at 8.5 Hz; α and β are separated
# by 14–15 Hz, and β and γ by 26–28 Hz; γ and high γ overlap at 59–61 Hz (all
# at −6 dB). MNE's default transitions make γ and high γ share 52–68 Hz.
TRANSITIONS = {
    "theta": (1.0, 1.0),
    "alpha": (1.0, 2.0),
    "beta": (2.0, 4.0),
    "gamma": (4.0, 2.0),
    "highgamma": (2.0, 5.0),
}
# Steps the filter spreads into the samples around them; the trunk repairs
# flux jumps, but what is left of one is still a step.
INVALID_NEAR = ("BAD_jump",)


def _filter_kwargs(band: str) -> dict:
    low, high = BANDS[band]
    l_trans, h_trans = TRANSITIONS[band]
    return dict(l_freq=low, h_freq=high, l_trans_bandwidth=l_trans, h_trans_bandwidth=h_trans)


def half_length(sfreq: float, band: str) -> int:
    """Samples on each side of a sample that its filtered value depends on."""
    return mne.filter.create_filter(None, sfreq, **_filter_kwargs(band), verbose=False).size // 2


def band_passed(raw: mne.io.BaseRaw, band: str, *, n_jobs: int = 1) -> mne.io.BaseRaw:
    """The magnetometers band-passed with the band's filter, as band power filters them."""
    return raw.copy().pick("mag").filter(**_filter_kwargs(band), n_jobs=n_jobs, verbose=False)


def analytic(raw: mne.io.BaseRaw, band: str, *, n_jobs: int = 1) -> mne.io.BaseRaw:
    """The magnetometers' band-passed analytic signal, as a complex Raw."""
    return band_passed(raw, band, n_jobs=n_jobs).apply_hilbert(n_jobs=n_jobs, verbose=False)


def invalid_samples(raw: mne.io.BaseRaw, half: int) -> np.ndarray:
    """Samples of the recording within ``half`` samples of its ends or of a flux jump."""
    invalid = np.zeros(raw.n_times, dtype=bool)
    invalid[:half] = True
    invalid[raw.n_times - half :] = True
    annotations = raw.annotations
    near = np.isin(annotations.description, INVALID_NEAR)
    if near.any():
        onsets = raw.time_as_index(
            annotations.onset[near], use_rounding=True, origin=annotations.orig_time
        )
        ends = raw.time_as_index(
            annotations.onset[near] + annotations.duration[near],
            use_rounding=True,
            origin=annotations.orig_time,
        )
        for onset, end in zip(onsets, ends):
            invalid[max(onset - half, 0) : min(end + half + 1, raw.n_times)] = True
    return invalid


def window(sfreq: float, lock: str) -> np.ndarray:
    """The analysis window of a lock as sample offsets from the lock event, on MNE's grid.

    ``mne.Epochs`` cuts the same samples, so ``offsets / sfreq`` are the epochs' times.
    """
    tmin, tmax = WINDOWS[lock]
    return np.arange(int(round(tmin * sfreq)), int(round(tmax * sfreq)) + 1)


def morph_map(subject: str, subjects_dir: str | Path) -> Path:
    """The subject's morph map with ``fsaverage``, which must already exist.

    MNE writes a missing map into ``subjects_dir`` on first use, and many jobs
    starting at once for one subject would write and read it at the same time.
    :func:`prepare_morph_map` builds it beforehand, once.
    """
    folder = Path(subjects_dir) / "morph-maps"
    names = (
        f"{subject}-{FSAVERAGE_SPACE}-morph.fif",
        f"{FSAVERAGE_SPACE}-{subject}-morph.fif",
    )
    for name in names:
        if (folder / name).is_file():
            return folder / name
    raise FileNotFoundError(
        f"No morph map between {subject} and {FSAVERAGE_SPACE} in {folder}; "
        "run `meg band-power-prepare` first"
    )


def prepare_morph_map(subject: str, subjects_dir: str | Path) -> Path:
    """Build the subject's morph map with ``fsaverage`` if it is missing (MNE writes it)."""
    mne.read_morph_map(subject, FSAVERAGE_SPACE, subjects_dir=subjects_dir, verbose=False)
    return morph_map(subject, subjects_dir)


def hcp_labels(subject: str, subjects_dir: str | Path) -> list[mne.Label]:
    """The 360 HCP-MMP1 regions, from ``fsaverage`` onto the subject's cortex.

    The parcellation has a ``???`` label per hemisphere for the medial wall,
    which is not a region and is left out. Morphing writes the morph maps into
    ``subjects_dir`` the first time.
    """
    all_labels = mne.read_labels_from_annot(
        FSAVERAGE_SPACE,
        PARCELLATION,
        subjects_dir=subjects_dir,
        verbose=False,
    )
    labels = [label for label in all_labels if not label.name.startswith("???")]
    return mne.morph_labels(labels, subject, FSAVERAGE_SPACE, subjects_dir, verbose=False)


def _fsaverage_source_space(subjects_dir: str | Path) -> mne.SourceSpaces:
    """The ``fsaverage`` ``oct6`` cortical source space."""
    return mne.setup_source_space(
        FSAVERAGE_SPACE,
        SPACING,
        subjects_dir=subjects_dir,
        add_dist=False,
        verbose=False,
    )


def fsaverage_morph(src: mne.SourceSpaces, subjects_dir: str | Path) -> mne.SourceMorph:
    """The morph of the subject's cortex onto ``fsaverage`` ``oct6``.

    MNE cannot morph the mixed source space (its volume has no interpolator),
    so only the cortical hemispheres are morphed.
    """
    target = _fsaverage_source_space(subjects_dir)
    return mne.compute_source_morph(
        mne.SourceSpaces(list(src[:2])),
        src[0]["subject_his_id"],
        FSAVERAGE_SPACE,
        subjects_dir=subjects_dir,
        src_to=target,
        verbose=False,
    )


def averaging_matrix(
    src: mne.SourceSpaces,
    labels: list[mne.Label],
    structures: dict[str, np.ndarray],
) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Sparse ``(regions + structures) x sources`` matrix averaging each region's sources.

    Sources follow the forward/inverse order: left cortex, right cortex, then
    the volume. A region or deep structure with no sources has an empty row
    (count 0) and is masked to ``NaN`` by callers.
    """
    n_left = int(src[0]["nuse"])
    n_right = int(src[1]["nuse"])
    n_cortex = n_left + n_right
    n_sources = int(sum(space["nuse"] for space in src))
    rows: list[int] = []
    cols: list[int] = []
    counts: list[int] = []
    for row, label in enumerate(labels):
        hemi = 0 if label.hemi == "lh" else 1
        offset = 0 if hemi == 0 else n_left
        where = np.flatnonzero(np.isin(src[hemi]["vertno"], label.vertices)) + offset
        rows.extend([row] * where.size)
        cols.extend(where.tolist())
        counts.append(int(where.size))
    for offset, name in enumerate(VOLUME_LABELS):
        where = n_cortex + structures.get(name, np.array([], dtype=int))
        rows.extend([len(labels) + offset] * where.size)
        cols.extend(where.tolist())
        counts.append(int(where.size))
    counts_arr = np.asarray(counts, dtype=int)
    weights = np.repeat(1.0 / np.maximum(counts_arr, 1), counts_arr)
    shape = (len(labels) + len(VOLUME_LABELS), n_sources)
    matrix = sparse.csr_matrix((weights, (rows, cols)), shape=shape, dtype=np.float64)
    return matrix, counts_arr


def matrix_power(
    weights: np.ndarray,
    signal: np.ndarray,
    average,
    *,
    n_vol: int = 0,
    chunk: int = 4000,
    dtype=np.float64,
) -> np.ndarray:
    """``average @ |weights @ z|**2`` for complex ``signal`` (sensors x samples), in chunks.

    The power is ``(W @ Re z)**2 + (W @ Im z)**2``, which keeps the real
    matrix ``W`` out of NumPy's complex products. With ``n_vol``, the last
    ``3 * n_vol`` rows of ``W`` are the deep sources' x, y and z, summed per
    source before ``average`` (regions and structures x sources, or a morph
    matrix). Used for the inverse (:func:`sources.inverse_matrix`) and the
    beamformer (:func:`sources.beamformer_matrix`) alike.
    """
    w = np.ascontiguousarray(weights, dtype=dtype)
    avg = average.astype(dtype)
    n_cortex = w.shape[0] - 3 * n_vol
    out = np.empty((avg.shape[0], signal.shape[1]), dtype=dtype)
    for start in range(0, signal.shape[1], chunk):
        end = min(start + chunk, signal.shape[1])
        zr = np.ascontiguousarray(signal[:, start:end].real, dtype=dtype)
        zi = np.ascontiguousarray(signal[:, start:end].imag, dtype=dtype)
        pr = w @ zr
        pi = w @ zi
        power = pr * pr + pi * pi
        if n_vol:
            vol_power = power[n_cortex:].reshape(n_vol, 3, -1).sum(axis=1)
            power = np.concatenate([power[:n_cortex], vol_power])
        out[:, start:end] = avg @ power
    return out


def validated_epoch_samples(
    events: np.ndarray,
    first_samp: int,
    offsets: np.ndarray,
    n_times: int,
) -> np.ndarray:
    """Epoch sample indices ``(n_epochs, n_offsets)`` verified to lie within ``[0, n_times)``."""
    samples = events[:, 0, None] - first_samp + offsets
    if samples.size and (samples.min() < 0 or samples.max() >= n_times):
        raise ValueError(
            f"epoch sample indices [{int(samples.min())}, {int(samples.max())}] "
            f"lie outside recording span [0, {n_times})"
        )
    return samples


def fsaverage_vertices(subjects_dir: str | Path) -> list[np.ndarray]:
    """The ``fsaverage`` ``oct6`` vertices the fsaverage power is on, left then right."""
    return [hemisphere["vertno"] for hemisphere in _fsaverage_source_space(subjects_dir)]


# The span of each event's response the regression estimates, seconds from the event.
RESPONSE_WINDOW = (-0.2, 0.8)
# The rate the responses are fitted at, and the low-pass before it: evoked responses carry little above 40 Hz.
RESPONSE_SFREQ = 100.0
RESPONSE_LOWPASS = 40.0


def remove_event_responses(
    raw: mne.io.BaseRaw,
    events_at: Callable[[float, int], tuple],
    n_folds: int | None = None,
    window: tuple[float, float] = RESPONSE_WINDOW,
) -> tuple[mne.io.BaseRaw, list[dict[str, mne.Evoked]]]:
    """The magnetometers with every event's response taken out, and the responses.

    ``events_at(sfreq, first_samp)`` gives the run's events at a rate, as
    ``task_events`` does: events, event types, covariates and each event's
    trial. MNE's ``linear_regression_raw`` estimates each event type's
    response over the whole run at once, so responses that overlap (tokens
    200 ms apart, a press amid tokens) are told apart; a covariate (one value
    per event, 0 where it does not apply) adds a response scaled by its value.
    The regression has a parameter per lag, and fitted on the events it
    cleans it also takes out the noise around them in proportion, most at
    the token rate's harmonics. It is therefore fitted on the run low-passed
    at ``RESPONSE_LOWPASS`` and decimated to ``RESPONSE_SFREQ`` (the
    regression's ``decim``, which keeps every n-th sample; ``Raw.resample``
    would shift the samples by half a period), six times fewer parameters
    than at 600 Hz, with the events placed on the decimated samples; the
    responses are brought back to the run's rate (MNE's polyphase
    resampling), placed at every event on its own sample and subtracted. With
    ``n_folds``, trials are split into folds and the responses subtracted at each
    fold's events are fitted on the other folds'. MNE's regression sees every
    sample, annotated ones included. ``raw`` is preloaded; returns a copy and the
    responses of each fit, at ``RESPONSE_SFREQ``.
    """
    cleaned = raw.copy().pick("mag")
    sfreq = cleaned.info["sfreq"]
    decim = int(round(sfreq / RESPONSE_SFREQ))
    fit = cleaned.copy().filter(None, RESPONSE_LOWPASS, verbose=False)
    fit_events, fit_ids, fit_covariates, fit_trials = events_at(RESPONSE_SFREQ, 0)
    fit_events[:, 0] = cleaned.first_samp + decim * fit_events[:, 0]
    events, event_id, covariates, trials = events_at(sfreq, cleaned.first_samp)
    folds = range(n_folds) if n_folds else [None]
    lags = np.arange(int(round(window[0] * sfreq)), int(round(window[1] * sfreq)) + 1)
    predicted = np.zeros_like(cleaned._data)
    responses = []
    for fold in folds:
        fitted = np.ones(len(fit_events), bool) if fold is None else fit_trials % n_folds != fold
        here = np.ones(len(events), bool) if fold is None else trials % n_folds == fold
        ids = {
            name: code for name, code in fit_ids.items() if np.any(fit_events[fitted, 2] == code)
        }
        fold_covariates = {name: values[fitted] for name, values in fit_covariates.items()} or None
        responses.append(
            mne.stats.linear_regression_raw(
                fit,
                fit_events[fitted],
                ids,
                tmin=window[0],
                tmax=window[1],
                covariates=fold_covariates,
                decim=decim,
            )
        )
        scales = {
            name: (events[:, 2] == event_id[name]).astype(float) for name in ids if name in event_id
        }
        scales |= {name: values for name, values in covariates.items() if name in responses[-1]}
        for name, scale in scales.items():
            used = here & (scale != 0)
            onsets = events[used, 0] - cleaned.first_samp
            values = scale[used]
            kernel = mne.filter.resample(
                responses[-1][name].data, up=decim, method="polyphase", verbose=False
            )[:, : lags.size]
            for j, lag in enumerate(lags):
                where = onsets + lag
                inside = (where >= 0) & (where < cleaned.n_times)
                predicted[:, where[inside]] += kernel[:, j : j + 1] * values[inside]
    cleaned._data -= predicted
    return cleaned, responses


def band_measure(
    power: np.ndarray,
    trial_ids: Sequence[str],
    *,
    measure: str | None = None,
    reference: np.ndarray | None = None,
) -> tuple[DataContainer, np.ndarray | None]:
    """Convert linear power (trials x sources x times) to the analysis ``measure``.

    ``"db_run"``: decibels relative to each trial's ``reference`` (trials x sources). ``"log10"``:
    log10 power minus ``reference`` (one value per source), or minus the mean over trials and
    times, which is then returned. ``None``: linear power. Non-finite values become ``NaN``.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        if measure == "db_run":
            values = 10.0 * np.log10(power / np.asarray(reference, dtype=np.float64)[:, :, None])
        elif measure == "log10":
            values = np.log10(power, dtype=np.float64)
        else:
            values = np.asarray(power, dtype=np.float64)
    values[~np.isfinite(values)] = np.nan
    ids = np.asarray(trial_ids, dtype=str).astype(object)
    container = DataContainer(values, dims=("obs", "space", "time"), ids=ids)
    if measure != "log10":
        return container, None
    if reference is not None:
        container.data -= np.asarray(reference, dtype=np.float64)[None, :, None]
        return container, None
    center = container.data.mean(dim=("obs", "time"))
    container.data -= center
    return container, center.to_numpy()


def decimate_complete(
    data: np.ndarray,
    factor: int = LATERALIZATION_DECIMATE_FACTOR,
    *,
    axis: int = -1,
    item_axes: tuple[int, ...] = (0,),
) -> tuple[np.ndarray, np.ndarray]:
    """Downsample along ``axis`` after dropping items with any missing sample.

    Items indexed by ``item_axes`` that contain any non-finite value are dropped before
    ``scipy.signal.decimate`` (whose zero-phase recursive filter would otherwise spread one
    gap across the whole epoch) and returned as ``NaN``. Returns ``(decimated, dropped_mask)``.
    """
    arr = np.asarray(data, dtype=float)
    norm_axis = axis % arr.ndim
    norm_items = tuple(ax % arr.ndim for ax in item_axes)
    check_axes = tuple(ax for ax in range(arr.ndim) if ax not in norm_items)
    complete = np.isfinite(arr).all(axis=check_axes)
    out_shape = list(arr.shape)
    out_shape[norm_axis] = (arr.shape[norm_axis] + factor - 1) // factor
    if complete.all():
        return signal.decimate(arr, factor, axis=norm_axis, zero_phase=True), ~complete
    out = np.full(out_shape, np.nan, dtype=float)
    if not complete.any():
        return out, ~complete
    other_axes = [ax for ax in range(arr.ndim) if ax not in norm_items]
    perm = [*norm_items, *other_axes]
    trans = np.transpose(arr, perm)
    item_shape = trans.shape[: len(norm_items)]
    flat = trans.reshape(-1, *trans.shape[len(norm_items) :])
    valid_idx = np.flatnonzero(complete.ravel())
    dec_valid = signal.decimate(
        flat[valid_idx], factor, axis=1 + other_axes.index(norm_axis), zero_phase=True
    )
    flat_out = np.full((flat.shape[0], *dec_valid.shape[1:]), np.nan, dtype=float)
    flat_out[valid_idx] = dec_valid
    out = np.transpose(flat_out.reshape(*item_shape, *dec_valid.shape[1:]), np.argsort(perm))
    return out, ~complete
