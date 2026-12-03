"""Band power in source space, from the continuous cleaned recordings, through
MNE-Python. Specification and rationale: ``docs/meg.md`` (Decisions, Band power).

    Raw.filter -> Raw.apply_hilbert                        (sensors, per band)
    -> Epochs at the kept epochs' events
    -> apply_inverse_epochs, sLORETA, three orientations    (complex, per trial)
    -> cortex: normal component, |z|^2; deep: sum of |z|^2 over x, y, z
    -> extract_label_time_course (mean of power)            (regions, structures)
    -> SourceMorph.apply                                    (fsaverage, power)

The inverse is linear, so the analytic signal filtered and transformed on the
sensors is the analytic signal of every source. Filtering the whole run gives
every trial the full span of the filter; samples within half a filter length
of the recording's ends or of a flux jump are invalid. MNE refuses a normal
orientation on a mixed source space, so the estimate is taken with all three
orientations and the cortex projected onto its normals.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from collections import deque
from itertools import repeat
from pathlib import Path

import mne
import numpy as np
from scipy import sparse

from meg_tokens.meg.epoching import WINDOWS
from meg_tokens.meg.sources import LAMBDA2, METHOD, VOLUME_LABELS, _identity, deep_label_averaging

BANDS = {
    "theta": (5.0, 8.0),
    "alpha": (9.0, 13.0),
    "beta": (16.0, 24.0),
    "gamma": (30.0, 60.0),
    "highgamma": (60.0, 90.0),
}
# Transition widths below and above each band, in Hz. A zero-phase FIR is down
# 6 dB half a transition outside the band, so neighbouring bands meet without
# overlapping: theta 4.5-8.5, alpha 8.5-14, beta 15-26, gamma 28-61, high gamma
# 59-92.5 Hz. Only gamma and high gamma, which share the 60 Hz edge, meet over
# a band (59-61 Hz). MNE's default transitions make them share 52-68 Hz.
TRANSITIONS = {
    "theta": (1.0, 1.0),
    "alpha": (1.0, 2.0),
    "beta": (2.0, 4.0),
    "gamma": (4.0, 2.0),
    "highgamma": (2.0, 5.0),
}
LOCKS = ("go", "decision", "enter")
PARCELLATION = "HCPMMP1"
# Steps the filter spreads into the samples around them; the trunk repairs
# flux jumps, but what is left of one is still a step.
INVALID_NEAR = ("BAD_jump",)


def _filter_kwargs(band: str) -> dict:
    low, high = BANDS[band]
    l_trans, h_trans = TRANSITIONS[band]
    return dict(
        l_freq=low, h_freq=high, l_trans_bandwidth=l_trans, h_trans_bandwidth=h_trans,
        filter_length="auto", phase="zero", fir_window="hamming", fir_design="firwin",
    )


def half_length(sfreq: float, band: str) -> int:
    """Samples on each side of a sample that its filtered value depends on."""
    return mne.filter.create_filter(None, sfreq, **_filter_kwargs(band), verbose=False).size // 2


def band_passed(raw: mne.io.BaseRaw, band: str, *, n_jobs: int = 1) -> mne.io.BaseRaw:
    """The magnetometers band-passed with the band's filter, as band power filters them."""
    return raw.copy().pick("mag").filter(**_filter_kwargs(band), pad="reflect_limited", n_jobs=n_jobs, verbose=False)


def analytic(raw: mne.io.BaseRaw, band: str, *, n_jobs: int = 1) -> mne.io.BaseRaw:
    """The magnetometers' band-passed analytic signal, as a complex Raw."""
    return (
        raw.copy().pick("mag")
        .filter(**_filter_kwargs(band), pad="reflect_limited", n_jobs=n_jobs, verbose=False)
        .apply_hilbert(envelope=False, n_jobs=n_jobs, verbose=False)
    )


def invalid_samples(raw: mne.io.BaseRaw, half: int) -> np.ndarray:
    """Samples of the recording within ``half`` samples of its ends or of a flux jump."""
    invalid = np.zeros(raw.n_times, dtype=bool)
    invalid[:half] = True
    invalid[raw.n_times - half:] = True
    annotations = raw.annotations
    near = np.isin(annotations.description, INVALID_NEAR)
    if near.any():
        onsets = raw.time_as_index(annotations.onset[near], use_rounding=True, origin=annotations.orig_time)
        ends = raw.time_as_index(annotations.onset[near] + annotations.duration[near], use_rounding=True,
                                 origin=annotations.orig_time)
        for onset, end in zip(onsets, ends):
            invalid[max(onset - half, 0): min(end + half + 1, raw.n_times)] = True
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
    for name in (f"{subject}-fsaverage-morph.fif", f"fsaverage-{subject}-morph.fif"):
        if (folder / name).is_file():
            return folder / name
    raise FileNotFoundError(
        f"No morph map between {subject} and fsaverage in {folder}; run `meg band-power-prepare` first"
    )


def prepare_morph_map(subject: str, subjects_dir: str | Path) -> Path:
    """Build the subject's morph map with ``fsaverage`` if it is missing (MNE writes it)."""
    mne.read_morph_map(subject, "fsaverage", subjects_dir=subjects_dir, verbose=False)
    return morph_map(subject, subjects_dir)


def hcp_labels(subject: str, subjects_dir: str | Path) -> list[mne.Label]:
    """The 360 HCP-MMP1 regions, from ``fsaverage`` onto the subject's cortex.

    The parcellation has a ``???`` label per hemisphere for the medial wall,
    which is not a region and is left out. Morphing writes the morph maps into
    ``subjects_dir`` the first time.
    """
    labels = [
        label for label in mne.read_labels_from_annot("fsaverage", PARCELLATION, subjects_dir=subjects_dir, verbose=False)
        if not label.name.startswith("???")
    ]
    if subject == "fsaverage":
        return labels
    return mne.morph_labels(labels, subject, "fsaverage", subjects_dir, verbose=False)


def deep_labels(subject: str, subjects_dir: str | Path) -> tuple[str, list[str]]:
    """The deep structures as MNE's volume labels: the subject's ``aseg`` and the structures' names."""
    return str(Path(subjects_dir) / subject / "mri" / "aseg.mgz"), list(VOLUME_LABELS)


def fsaverage_morph(src: mne.SourceSpaces, subjects_dir: str | Path) -> mne.SourceMorph:
    """The morph of the subject's cortex onto ``fsaverage`` ``oct6``.

    MNE cannot morph the mixed source space (its volume has no interpolator);
    the cortex alone morphs, and is applied here to power, never to signed
    time courses.
    """
    target = mne.setup_source_space("fsaverage", "oct6", subjects_dir=subjects_dir, add_dist=False, verbose=False)
    return mne.compute_source_morph(
        mne.SourceSpaces(list(src[:2])), src[0]["subject_his_id"], "fsaverage", subjects_dir=subjects_dir,
        src_to=target, verbose=False,
    )


def _power(stc):
    """|z|^2 of a complex estimate; a vector estimate's three orientations summed."""
    power = np.abs(stc.data) ** 2
    if power.ndim == 3:
        return mne.VolSourceEstimate(power.sum(axis=1), stc.vertices, stc.tmin, stc.tstep, stc.subject)
    return mne.SourceEstimate(power, stc.vertices, stc.tmin, stc.tstep, stc.subject)


def trial_power(
    epochs: mne.BaseEpochs,
    inv: mne.minimum_norm.InverseOperator,
    labels: list[mne.Label],
    deep: tuple[str, list[str]],
    morph: mne.SourceMorph | None = None,
) -> Iterator[tuple[np.ndarray, np.ndarray | None]]:
    """For each trial of complex epochs, its region and deep-structure power and its fsaverage power.

    ``inv`` is prepared (``mne.minimum_norm.prepare_inverse_operator``). A
    region's power is the mean of its sources' |z|^2 (``mode="mean"`` on the
    power estimate, so nothing cancels); a deep structure's, the mean over its
    sources of the three orientations' summed |z|^2, which does not depend on
    the axes. Yields (regions + structures) x times, and fsaverage sources x
    times when ``morph`` is given. A region with no source is NaN.
    """
    src = inv["src"]
    estimates = mne.minimum_norm.apply_inverse_epochs(
        epochs, inv, LAMBDA2, METHOD, pick_ori="vector", prepared=True, return_generator=True, verbose=False,
    )
    # Each estimate (about 1 GB: three orientations, complex) is read once and
    # let go; what the other streams need from it waits in a one-item queue.
    # itertools.tee would keep up to 57 estimates alive, in its blocks.
    deep_waiting, cortex_waiting = deque(), deque()

    def cortex() -> Iterator[mne.SourceEstimate]:
        for stc in estimates:
            deep_waiting.append(_power(stc.volume()))
            power = _power(stc.surface().project("normal", src[:2])[0])
            if morph is not None:
                cortex_waiting.append(power)
            yield power

    deep_power = (deep_waiting.popleft() for _ in repeat(None))
    fsaverage = repeat(None) if morph is None else (morph.apply(cortex_waiting.popleft()).data for _ in repeat(None))
    regions = mne.extract_label_time_course(
        cortex(), labels, src[:2], mode="mean", allow_empty=True, return_generator=True, verbose=False,
    )
    structures = mne.extract_label_time_course(
        deep_power, deep, src[2:], mode="mean", mri_resolution=False, allow_empty="ignore",
        return_generator=True, verbose=False,
    )
    deep_empty = deep_label_averaging(src[2:], names=deep[1], aseg=deep[0]).sum(axis=1) == 0
    empty = np.r_[[len(label.restrict(src[:2]).vertices) == 0 for label in labels], deep_empty]
    for region, structure, average in zip(regions, structures, fsaverage):
        power = np.concatenate([region, structure])
        power[empty] = np.nan
        yield power, average



def deep_trial_power(epochs: mne.BaseEpochs, inv: mne.minimum_norm.InverseOperator) -> Iterator[np.ndarray]:
    """For each trial of complex epochs, the power of every deep source, sources x times.

    A deep source has no surface to be normal to: its power is the sum over x,
    y and z of |z|^2, which does not depend on the axes. ``inv`` is prepared;
    MNE applies the whole operator, and only the volume's estimate is kept.
    """
    for stc in mne.minimum_norm.apply_inverse_epochs(
        epochs, inv, LAMBDA2, METHOD, pick_ori="vector", prepared=True, return_generator=True, verbose=False,
    ):
        yield _power(stc.volume()).data


def averaging_matrix(
    src: mne.SourceSpaces,
    labels: list[mne.Label],
    structures: dict[str, np.ndarray],
) -> tuple[sparse.csr_matrix, np.ndarray]:
    """A ``(regions + structures) x sources`` sparse matrix averaging each region's or structure's sources.

    Sources follow the forward/inverse order: left cortex, right cortex, then
    the volume. A region or deep structure with no sources has an empty row
    (count 0) and is masked to ``NaN`` by callers.
    """
    n_left, n_right = int(src[0]["nuse"]), int(src[1]["nuse"])
    n_cortex = n_left + n_right
    n_sources = int(sum(space["nuse"] for space in src))
    rows: list[int] = []
    cols: list[int] = []
    counts: list[int] = []
    for row, label in enumerate(labels):
        hemi = 0 if label.hemi == "lh" else 1
        where = np.flatnonzero(np.isin(src[hemi]["vertno"], label.vertices)) + (0 if hemi == 0 else n_left)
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
    matrix = sparse.csr_matrix(
        (weights, (rows, cols)), shape=(len(labels) + len(VOLUME_LABELS), n_sources), dtype=np.float64,
    )
    return matrix, counts_arr


def inverse_power_kernel(
    info: mne.Info,
    inv: mne.minimum_norm.InverseOperator,
    *,
    method: str = METHOD,
    lambda2: float = LAMBDA2,
) -> tuple[list[str], np.ndarray, int, int]:
    """Inverse matrix for band power: cortex rows projected onto normals, deep rows kept on x, y, z.

    Built the way MNE builds its resolution-matrix kernel (applying the inverse
    to an identity :class:`mne.EvokedArray`, ``minimum_norm/resolution_matrix.py:475-498``)
    and projecting cortical rows once via MNE's
    :meth:`mne.VectorSourceEstimate.project`.
    """
    if info["projs"] or inv["projs"]:
        raise ValueError(
            f"inverse_power_kernel expects zero SSP projectors (got info={len(info['projs'])}, inv={len(inv['projs'])})"
        )
    names = list(inv["eigen_fields"]["col_names"])
    ev_id = _identity(info, names)
    stc_id = mne.minimum_norm.apply_inverse(
        ev_id, inv, lambda2, method, pick_ori="vector", verbose=False,
    )
    src = inv["src"]
    if src.kind == "mixed":
        k_cortex = stc_id.surface().project("normal", src[:2])[0].data
        k_vol = stc_id.volume().data.reshape(-1, len(names))
        n_cortex = int(k_cortex.shape[0])
        n_vol = int(stc_id.volume().data.shape[0])
        matrix = np.ascontiguousarray(np.vstack([k_cortex, k_vol]), dtype=np.float64)
    elif src.kind == "surface":
        k_cortex = stc_id.project("normal", src)[0].data
        n_cortex = int(k_cortex.shape[0])
        n_vol = 0
        matrix = np.ascontiguousarray(k_cortex, dtype=np.float64)
    else:
        raise ValueError(f"unsupported source space kind for inverse_power_kernel: {src.kind!r}")
    if np.iscomplexobj(matrix):
        raise ValueError("inverse_power_kernel expected a real-valued inverse matrix")
    return names, matrix, n_cortex, n_vol


def split_region_power(
    kernel: np.ndarray,
    signal: np.ndarray,
    matrix: sparse.csr_matrix,
    n_cortex: int,
    n_vol: int,
    *,
    chunk: int = 4000,
    dtype=np.float64,
) -> np.ndarray:
    """Apply real ``kernel`` to complex analytic ``signal`` via split real/imaginary BLAS products.

    Evaluates ``(K @ z.real)**2 + (K @ z.imag)**2`` in sample chunks to avoid
    NumPy complex promotion of the real matrix, sums the three axes for every
    deep source, and averages across vertices with the sparse ``matrix``.
    """
    out = np.empty((matrix.shape[0], signal.shape[1]), dtype=dtype)
    k_mat = np.ascontiguousarray(kernel, dtype=dtype)
    avg = matrix.astype(dtype)
    for start in range(0, signal.shape[1], chunk):
        end = min(start + chunk, signal.shape[1])
        zr = np.ascontiguousarray(signal[:, start:end].real, dtype=dtype)
        zi = np.ascontiguousarray(signal[:, start:end].imag, dtype=dtype)
        pr = k_mat @ zr
        pi = k_mat @ zi
        power = pr * pr + pi * pi
        if n_vol:
            combined = np.empty((n_cortex + n_vol, end - start), dtype=dtype)
            combined[:n_cortex] = power[:n_cortex]
            combined[n_cortex:] = power[n_cortex:].reshape(n_vol, 3, -1).sum(axis=1)
        else:
            combined = power
        out[:, start:end] = avg @ combined
    return out


def split_fsaverage_power(
    cortex_kernel: np.ndarray,
    signal: np.ndarray,
    morph: mne.SourceMorph,
    src: mne.SourceSpaces,
    *,
    chunk: int = 4000,
    dtype=np.float64,
) -> np.ndarray:
    """Cortical power morphed to ``fsaverage`` via ``morph.morph_mat`` using split real/imaginary BLAS."""
    for hemi, expected, actual in zip(
        ("left", "right"), morph.src_data["vertices_from"], (src[0]["vertno"], src[1]["vertno"]),
    ):
        if not np.array_equal(expected, actual):
            raise ValueError(f"{hemi} hemisphere vertices of morph do not match source space")
    morph_mat = morph.morph_mat.astype(dtype)
    out = np.empty((morph_mat.shape[0], signal.shape[1]), dtype=dtype)
    k_mat = np.ascontiguousarray(cortex_kernel, dtype=dtype)
    for start in range(0, signal.shape[1], chunk):
        end = min(start + chunk, signal.shape[1])
        zr = np.ascontiguousarray(signal[:, start:end].real, dtype=dtype)
        zi = np.ascontiguousarray(signal[:, start:end].imag, dtype=dtype)
        pr = k_mat @ zr
        pi = k_mat @ zi
        out[:, start:end] = morph_mat @ (pr * pr + pi * pi)
    return out


def validated_epoch_samples(
    events: np.ndarray, first_samp: int, offsets: np.ndarray, n_times: int,
) -> np.ndarray:
    """Epoch sample indices ``(n_epochs, n_offsets)`` verified to lie strictly within ``[0, n_times)``."""
    samples = events[:, 0, None] - first_samp + offsets
    if samples.size and (samples.min() < 0 or samples.max() >= n_times):
        raise ValueError(
            f"epoch sample indices [{int(samples.min())}, {int(samples.max())}] "
            f"lie outside recording span [0, {n_times})"
        )
    return samples


def fsaverage_vertices(subjects_dir: str | Path) -> list[np.ndarray]:
    """The ``fsaverage`` ``oct6`` vertices the fsaverage power is on, left then right."""
    target = mne.setup_source_space("fsaverage", "oct6", subjects_dir=subjects_dir, add_dist=False, verbose=False)
    return [hemisphere["vertno"] for hemisphere in target]

__all__ = [
    "BANDS", "TRANSITIONS", "LOCKS", "PARCELLATION", "INVALID_NEAR",
    "half_length", "band_passed", "analytic", "invalid_samples", "window",
    "morph_map", "prepare_morph_map", "hcp_labels", "deep_labels", "fsaverage_morph",
    "averaging_matrix", "inverse_power_kernel", "split_region_power", "split_fsaverage_power",
    "validated_epoch_samples", "trial_power",
    "deep_trial_power", "fsaverage_vertices", "RESPONSE_WINDOW", "remove_event_responses",
]


# The span of each event's response the regression estimates, seconds from the event.
RESPONSE_WINDOW = (-0.2, 0.8)
# The rate the responses are fitted at, and the low-pass before it: evoked responses carry little above 40 Hz.
RESPONSE_SFREQ = 100.0
RESPONSE_LOWPASS = 40.0


def remove_event_responses(
    raw: mne.io.BaseRaw, events_at: Callable[[float, int], tuple], n_folds: int | None = None,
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
    resampling), placed at every event on its own sample and subtracted. With ``n_folds``, trials are split into folds
    and the responses subtracted at each fold's events are fitted on the
    other folds'. MNE's regression sees every sample, annotated ones
    included. ``raw`` is preloaded; returns a copy and the responses of each
    fit, at ``RESPONSE_SFREQ``.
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
        ids = {name: code for name, code in fit_ids.items() if np.any(fit_events[fitted, 2] == code)}
        responses.append(mne.stats.linear_regression_raw(
            fit, fit_events[fitted], ids, tmin=window[0], tmax=window[1],
            covariates={name: values[fitted] for name, values in fit_covariates.items()} or None, decim=decim,
        ))
        scales = {name: (events[:, 2] == event_id[name]).astype(float) for name in ids if name in event_id}
        scales |= {name: values for name, values in covariates.items() if name in responses[-1]}
        for name, scale in scales.items():
            used = here & (scale != 0)
            onsets, values = events[used, 0] - cleaned.first_samp, scale[used]
            kernel = mne.filter.resample(responses[-1][name].data, up=decim, method="polyphase", verbose=False)[:, :lags.size]
            for j, lag in enumerate(lags):
                where = onsets + lag
                inside = (where >= 0) & (where < cleaned.n_times)
                predicted[:, where[inside]] += kernel[:, j:j + 1] * values[inside]
    cleaned._data -= predicted
    return cleaned, responses
