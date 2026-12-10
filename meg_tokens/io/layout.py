"""Central construction of persisted derivative paths."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

from meg_tokens.core import condition_key, normalize_subject_id, parse_run_label
from meg_tokens.core.constants import (
    DEFAULT_APERIODIC_MODE,
    DEFAULT_STATE_SPACE_CELL,
    DEFAULT_TASK,
    PARCELLATION,
)

from .contract import derivative_path


def _condition(value: Optional[str]) -> Optional[str]:
    return condition_key(value) if value else None


def _description(*parts: Optional[str]) -> Optional[str]:
    values = [str(part) for part in parts if part]
    return "-".join(values) if values else None


@dataclass(frozen=True)
class DerivativeLayout:
    """Build exact MEG Tokens derivative paths from canonical entities."""

    root: Path
    task: str = DEFAULT_TASK

    def __init__(
        self,
        root: str | Path,
        *,
        task: str = DEFAULT_TASK,
    ) -> None:
        object.__setattr__(self, "root", Path(root))
        object.__setattr__(self, "task", task)

    def path(
        self,
        *,
        subject: str,
        suffix: str,
        extension: str,
        datatype: str = "meg",
        run: Optional[str] = None,
        processing: Optional[str] = None,
        space: Optional[str] = None,
        description: Optional[str] = None,
    ) -> Path:
        # The single place a subject label is canonicalized. Labels arrive
        # canonical -- the CLI normalizes on entry, the staged tree is
        # canonical by construction -- so this is the funnel, not repeated
        # validation by every caller.
        return derivative_path(
            self.root,
            subject=normalize_subject_id(subject) if subject.lower() != "group" else "group",
            suffix=suffix,
            extension=extension,
            datatype=datatype,
            task=self.task,
            run=run,
            processing=processing,
            space=space,
            description=description,
        )

    def behavior(self, *, subject: str, run: str, condition: str) -> Path:
        run_number, inferred = parse_run_label(run)
        return self.path(
            subject=subject,
            datatype="beh",
            run=run_number,
            description=_condition(condition or inferred),
            suffix="beh",
            extension=".tsv",
        )

    def find_behavior(
        self,
        *,
        subject: str,
        run: str,
        condition: Optional[str] = None,
    ) -> Path:
        """Find the unique behavior table for one run."""
        run_number, inferred = parse_run_label(run)
        condition = condition or inferred
        directory = self.root / "derivatives" / f"sub-{subject}" / "beh"
        if condition:
            candidates = [self.behavior(subject=subject, run=run_number, condition=condition)]
        else:
            candidates = sorted(
                directory.glob(f"sub-{subject}_task-{self.task}_run-{run_number}_desc-*_beh.tsv")
            )
        existing = [path for path in candidates if path.is_file()]
        if not existing:
            raise FileNotFoundError(
                f"No behavior TSV derivative found for subject={subject}, "
                f"run={run_number} under {self.root}"
            )
        if len(existing) > 1:
            raise ValueError(
                f"Multiple behavior TSV derivatives matched subject={subject}, "
                f"run={run_number}: {existing}"
            )
        return existing[0]

    def behavior_tables(
        self,
        *,
        subjects: Optional[Sequence[str]] = None,
        conditions: Optional[Sequence[str]] = None,
    ) -> list[Path]:
        """Find parsed behavior derivatives using canonical entities."""
        subject_filter = (
            {normalize_subject_id(subject) for subject in subjects} if subjects else None
        )
        condition_filter = (
            {condition_key(condition) for condition in conditions} if conditions else None
        )
        pattern = f"derivatives/sub-*/beh/sub-*_task-{self.task}_run-*_desc-*_beh.tsv"
        selected = []
        for path in sorted(self.root.glob(pattern)):
            if not path.is_file():
                continue
            subject = path.name.split("_", 1)[0].replace("sub-", "")
            description = path.stem.split("_desc-", 1)[1].rsplit("_beh", 1)[0]
            if subject_filter is not None and subject not in subject_filter:
                continue
            if condition_filter is not None and condition_key(description) not in condition_filter:
                continue
            selected.append(path)
        if not selected:
            raise FileNotFoundError(
                f"No behavior derivatives matched subjects={subjects}, "
                f"conditions={conditions} under {self.root}"
            )
        return selected

    def behavior_summary(self) -> Path:
        """Return the group behavior summary derivative path."""
        return self.path(
            subject="group",
            datatype="beh",
            description="summary",
            suffix="beh",
            extension=".tsv",
        )

    def behavior_group_statistics(self) -> Path:
        """Return the paired group behavior statistics derivative path."""
        return self.path(
            subject="group",
            datatype="beh",
            description="groupstats",
            suffix="beh",
            extension=".tsv",
        )

    def behavior_trial_features(self) -> Path:
        """Return the trial-level behavior feature derivative path."""
        return self.path(
            subject="group",
            datatype="beh",
            description="trialfeatures",
            suffix="beh",
            extension=".tsv",
        )

    def behavior_analysis(self, name: str) -> Path:
        """Return a group behavior derivative path for one named analysis.

        Used by the Stage 2b behavioral characterization analyses, each of
        which writes its own subject-level table and, where it has one, a
        matching group-statistics table.
        """
        if not name or not name.isalnum():
            raise ValueError(
                "Behavior analysis names must be non-empty and alphanumeric "
                f"so that they stay valid BIDS description entities: {name!r}"
            )
        return self.path(
            subject="group",
            datatype="beh",
            description=name,
            suffix="beh",
            extension=".tsv",
        )

    def behavior_subject_analysis(self, subject: str, name: str) -> Path:
        """Return one subject's own table for a named behavior analysis.

        The counterpart of :meth:`behavior_analysis` for analyses expensive
        enough to be computed one subject at a time and pooled afterwards.
        """
        if not name or not name.isalnum():
            raise ValueError(
                "Behavior analysis names must be non-empty and alphanumeric "
                f"so that they stay valid BIDS description entities: {name!r}"
            )
        return self.path(
            subject=subject,
            datatype="beh",
            description=name,
            suffix="beh",
            extension=".tsv",
        )

    def preprocessed_raw(
        self,
        *,
        subject: str,
        run: str,
        condition: Optional[str] = None,
        processing: str = "clean",
    ) -> Path:
        run_number, inferred = parse_run_label(run)
        condition = condition or inferred
        return self.path(
            subject=subject,
            run=run_number,
            processing=processing,
            description=_condition(condition) or processing,
            suffix="raw",
            extension=".fif",
        )

    def artifact_raw(
        self,
        *,
        subject: str,
        run: str,
        condition: Optional[str] = None,
        processing: str = "clean",
    ) -> Path:
        run_number, inferred = parse_run_label(run)
        return self.path(
            subject=subject,
            run=run_number,
            processing=processing,
            description=_description(_condition(condition or inferred), "artifact"),
            suffix="raw",
            extension=".fif",
        )

    def epochs(
        self,
        *,
        subject: str,
        run: str,
        condition: Optional[str],
        alignment: str,
        stream: str,
    ) -> Path:
        """One run's epochs around one lock, from one preprocessing stream."""
        run_number, inferred = parse_run_label(run)
        return self.path(
            subject=subject,
            run=run_number,
            processing=stream,
            description=_description(_condition(condition or inferred), alignment),
            suffix="epo",
            extension=".fif",
        )

    def epoch_amplitudes(self, *, subject: str, stream: str) -> Path:
        """One subject's per-epoch peak-to-peak table, every run and lock of one stream."""
        return self.path(
            subject=subject,
            processing=stream,
            description="epochamplitudes",
            suffix="meg",
            extension=".tsv",
        )

    def epoch_thresholds(self, *, stream: str) -> Path:
        """The cohort's outlier threshold per lock and magnetometer, for one stream."""
        return self.path(
            subject="group",
            processing=stream,
            description="epochthresholds",
            suffix="meg",
            extension=".tsv",
        )

    def source(
        self,
        *,
        subject: str,
        suffix: str,
        extension: str,
        run: Optional[str] = None,
        condition: Optional[str] = None,
        description: Optional[str] = None,
        processing: Optional[str] = None,
        space: Optional[str] = None,
    ) -> Path:
        run_number = None
        inferred = None
        if run is not None:
            run_number, inferred = parse_run_label(run)
        return self.path(
            subject=subject,
            run=run_number,
            processing=processing,
            space=space,
            description=_description(_condition(condition or inferred), description),
            suffix=suffix,
            extension=extension,
        )

    def source_models(self, *, subject: str) -> dict[str, Path]:
        """One subject's noise covariance, BEM solution and source space."""
        return {
            "cov": self.path(subject=subject, description="noise", suffix="cov", extension=".fif"),
            "bem": self.path(subject=subject, suffix="bem", extension=".fif"),
            "src": self.path(subject=subject, space="subject", suffix="src", extension=".fif"),
        }

    def band_noise_cov(self, *, subject: str, band: str) -> Path:
        """One subject's empty-room noise covariance band-passed to ``band``."""
        return self.path(
            subject=subject, description=f"noise-{band}", suffix="cov", extension=".fif"
        )

    def trans(self, *, subject: str, run: str, condition: str) -> Path:
        """One recording's MEG-MRI transform, as coregistration writes it."""
        return self.source(
            subject=subject, run=run, condition=condition, suffix="trans", extension=".fif"
        )

    def forward(self, *, subject: str, run: str, condition: str) -> Path:
        """One recording's forward model; it does not depend on the stream."""
        return self.source(
            subject=subject, run=run, condition=condition, suffix="fwd", extension=".fif"
        )

    def inverse(self, *, subject: str, run: str, condition: str, stream: str) -> Path:
        """One recording's inverse operator for one stream."""
        return self.source(
            subject=subject,
            run=run,
            condition=condition,
            processing=stream,
            suffix="inv",
            extension=".fif",
        )

    def band_power(
        self, *, subject: str, stream: str, lock: str, space: str, variant: Optional[str] = None
    ) -> Path:
        """Single-trial band power around one lock across Fast/Slow runs, stream, and space.

        ``variant`` names a second copy computed differently, ``induced`` for
        the task events' responses taken out (``band_power_run``).
        """
        return self.path(
            subject=subject,
            processing=stream,
            space=space,
            description=_description(lock, variant),
            suffix="power",
            extension=".h5",
        )

    def band_power_part(
        self,
        *,
        subject: str,
        run: str,
        condition: str,
        stream: str,
        band: str,
        space: str,
        variant: Optional[str] = None,
    ) -> Path:
        """One run's band power in one band, every lock: a part of the subject's band power."""
        run_number, inferred = parse_run_label(run)
        return self.path(
            subject=subject,
            run=run_number,
            processing=stream,
            space=space,
            description=_description(_condition(condition or inferred), band, variant),
            suffix="power",
            extension=".h5",
        )

    def band_power_means(
        self, *, subject: str, stream: str, lock: str, variant: Optional[str] = None
    ) -> Path:
        """Mean band power per condition and decision-time quintile around one lock."""
        return self.path(
            subject=subject,
            processing=stream,
            space=PARCELLATION,
            description=_description(lock, variant),
            suffix="powermeans",
            extension=".h5",
        )

    def band_power_means_space(
        self,
        *,
        subject: str,
        stream: str,
        lock: str,
        band: str,
        space: str,
        variant: Optional[str] = None,
    ) -> Path:
        """Mean band power per condition and decision-time quintile on ``fsaverage``.

        Covers one lock and band across the cortex's 8,196 sources.
        """
        return self.path(
            subject=subject,
            processing=stream,
            space=space,
            description=_description(lock, band, variant),
            suffix="powermeans",
            extension=".h5",
        )

    def band_power_trials(self, *, subject: str, stream: str, lock: str) -> Path:
        """The trials of a subject's band power, in its order: one row per trial, both spaces."""
        return self.path(
            subject=subject,
            processing=stream,
            description=lock,
            suffix="trials",
            extension=".tsv",
        )

    def evoked(self, *, subject: str, stream: str, lock: str, space: str) -> Path:
        """Twelve condition averages around one lock in source space (HCPMMP1/fsaverage)."""
        return self.path(
            subject=subject,
            processing=stream,
            space=space,
            description=lock,
            suffix="erp",
            extension=".h5",
        )

    def evoked_sensors(
        self, *, subject: str, run: str, condition: str, stream: str, lock: str
    ) -> Path:
        """One run's sensor condition averages around one lock (MNE evoked file)."""
        run_number, inferred = parse_run_label(run)
        return self.path(
            subject=subject,
            run=run_number,
            processing=stream,
            description=_description(_condition(condition or inferred), lock),
            suffix="ave",
            extension=".fif",
        )

    def raw_staging_manifest(self) -> Path:
        """Path to the group-level Stage 0 raw-BIDSification manifest."""
        return self.path(
            subject="group",
            datatype="meg",
            description="rawstaging",
            suffix="manifest",
            extension=".tsv",
        )

    def checks(
        self, *, subject: str, check: str, stream: Optional[str] = None, extension: str = ".h5"
    ) -> Path:
        """One subject's measurements for a report check (``cleaning``), or ``group``."""
        return self.path(
            subject=subject,
            processing=stream,
            description=check,
            suffix="checks",
            extension=extension,
        )

    def checks_figure(self, *, view: str, extension: str) -> Path:
        """One of the report's MEG figures, beside the behavioural ones under ``sub-group/fig``."""
        return self.path(
            subject="group",
            datatype="fig",
            description=f"checks-{view}",
            suffix="meg",
            extension=extension,
        )

    def sensor_spectra(self, *, subject: str, stream: str, lock: str) -> Path:
        """One subject's trial-averaged magnetometer spectra around one lock."""
        return self.path(
            subject=subject, processing=stream, description=lock, suffix="psd", extension=".h5"
        )

    def band_choice(
        self,
        *,
        stream: str,
        lock: str,
        aperiodic: str,
        suffix: str,
        extension: str,
        datatype: str = "meg",
    ) -> Path:
        """Cohort band choice from spectral peaks: specparam JSON, HDF5 readings, and figures.

        A knee aperiodic component is named in the description; the fixed default is omitted.
        """
        ap_desc = None if aperiodic == DEFAULT_APERIODIC_MODE else aperiodic
        return self.path(
            subject="group",
            datatype=datatype,
            processing=stream,
            description=_description(lock, ap_desc),
            suffix=suffix,
            extension=extension,
        )


@dataclass(frozen=True)
class StateSpaceLayout:
    """Output paths for one state-space analysis run under ``output_root``."""

    output_root: Path

    def __init__(self, output_root: str | Path) -> None:
        object.__setattr__(self, "output_root", Path(output_root))

    def config_copy(self) -> Path:
        return self.output_root / "config.toml"

    def provenance(self, step: str) -> Path:
        return self.output_root / f"{step}_provenance.json"

    def trial_table(self, *, subject: str, lock: str) -> Path:
        sub = normalize_subject_id(subject)
        return self.output_root / "trial_tables" / f"sub-{sub}_lock-{lock}_trials.tsv"

    def trial_latents(self, *, subject: str, lock: str) -> Path:
        sub = normalize_subject_id(subject)
        return self.output_root / "trial_tables" / f"sub-{sub}_lock-{lock}_latents.h5"

    def trial_summary(self) -> Path:
        return self.output_root / "trial_tables" / "summary.tsv"

    def pca_band(self, *, band: str) -> Path:
        return self.output_root / "pca" / f"band-{band}_pca.h5"

    def pca_replication(self, *, band: str) -> Path:
        return self.output_root / "pca" / f"band-{band}_replication.h5"

    def pca_single_trials(self, *, subject: str, lock: str) -> Path:
        sub = normalize_subject_id(subject)
        return self.output_root / "pca" / "single_trials" / f"sub-{sub}_lock-{lock}_scores.h5"

    def pca_summary(self) -> Path:
        return self.output_root / "pca" / "summary.tsv"

    def pca_run_baselines(self) -> Path:
        return self.output_root / "pca" / "run_baselines.h5"

    def geometry_band(self, *, band: str) -> Path:
        return self.output_root / "geometry" / f"band-{band}_geometry.h5"

    def geometry_summary(self) -> Path:
        return self.output_root / "geometry" / "summary.tsv"


def shift_tag(shift_s: float) -> str | None:
    """Directory tag for a non-zero commitment shift (e.g. 0.1 -> 'shift_plus100ms')."""
    if shift_s == 0.0:
        return None
    ms = int(round(shift_s * 1000.0))
    prefix = "shift_plus" if ms >= 0 else "shift_minus"
    return f"{prefix}{abs(ms)}ms"


@dataclass(frozen=True)
class StateSpaceAnalysisLayout:
    """Output paths under ``BIDS/derivatives/state_space_analysis/``."""

    output_root: Path

    def __init__(self, output_root: str | Path) -> None:
        object.__setattr__(self, "output_root", Path(output_root))

    def dataset_description(self) -> Path:
        return self.output_root / "dataset_description.json"

    def config_copy(self) -> Path:
        return self.output_root / "config.toml"

    def provenance(self, step: str) -> Path:
        return self.output_root / f"{step}_provenance.json"

    def figures_dir(self, cell: str = DEFAULT_STATE_SPACE_CELL) -> Path:
        if cell == DEFAULT_STATE_SPACE_CELL:
            return self.output_root / "figures"
        return self.output_root / "robustness" / cell / "figures"

    def steps_config(self, cell: str) -> Path:
        """Steps TOML of a robustness cell, written by ``state_space_robustness_steps.sh``."""
        return self.output_root / "robustness" / cell / "steps_config.toml"

    def steps_layout(self, cell: str, *, base_steps_root: str | Path) -> StateSpaceLayout:
        if cell == DEFAULT_STATE_SPACE_CELL:
            return StateSpaceLayout(base_steps_root)
        return StateSpaceLayout(self.output_root / "robustness" / cell / "steps")

    def tables_dir(
        self,
        cell: str = DEFAULT_STATE_SPACE_CELL,
        *,
        shift_s: float = 0.0,
    ) -> Path:
        tag = shift_tag(shift_s)
        if tag is not None:
            base = self.output_root / "robustness" / tag
            return base / "tables" if cell == DEFAULT_STATE_SPACE_CELL else base / cell / "tables"
        if cell == DEFAULT_STATE_SPACE_CELL:
            return self.output_root / "tables"
        return self.output_root / "robustness" / cell / "tables"

    def table(
        self,
        subdir: str,
        filename: str,
        cell: str = DEFAULT_STATE_SPACE_CELL,
        *,
        shift_s: float = 0.0,
    ) -> Path:
        return self.tables_dir(cell, shift_s=shift_s) / subdir / filename

    def provenance_layout(
        self,
        cells: Sequence[str],
        *,
        shift_s: float = 0.0,
    ) -> StateSpaceLayout:
        tag = shift_tag(shift_s)
        if tag is not None:
            base = self.output_root / "robustness" / tag
            if DEFAULT_STATE_SPACE_CELL in cells or len(cells) != 1:
                return StateSpaceLayout(base)
            return StateSpaceLayout(base / cells[0])
        if DEFAULT_STATE_SPACE_CELL in cells:
            return StateSpaceLayout(self.output_root)
        if len(cells) == 1:
            return StateSpaceLayout(self.output_root / "robustness" / cells[0])
        return StateSpaceLayout(self.output_root / "robustness")
