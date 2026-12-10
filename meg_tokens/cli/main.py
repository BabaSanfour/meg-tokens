"""Unified MEG Tokens command-line interface."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from typing import Callable, Optional, Sequence

import mne

from meg_tokens import __version__
from meg_tokens.core import (
    BANDS,
    EPOCH_LOCKS,
    STREAMS,
    BandChoiceConfig,
    EpochingConfig,
    ProjectConfig,
    RunSpec,
    StateSpaceConfig,
    condition_key,
    normalize_subject_id,
)
from meg_tokens.core.constants import (
    APERIODIC_MODES,
    BAND_NAMES,
    BEHAVIOR_ANALYSIS_CONDITIONS,
    DEFAULT_APERIODIC_MODE,
    DEFAULT_FIT_LOCK,
)

Handler = Callable[[object, argparse.Namespace], object]


def build_parser() -> argparse.ArgumentParser:
    """Build the side-effect-free project command parser."""
    parser = argparse.ArgumentParser(prog="meg-tokens")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--config",
        required=True,
        help="Project or state-space TOML configuration.",
    )
    domains = parser.add_subparsers(dest="domain", required=True)

    # --- state-space (TOML-driven state-space analysis pipeline) -------------
    state_space = domains.add_parser(
        "state-space",
        help="State-space analysis pipeline (trial-tables, pca, geometry from TOML).",
    )
    state_space_commands = state_space.add_subparsers(dest="state_space_command", required=True)
    trial_tables = state_space_commands.add_parser(
        "trial-tables",
        help="Step 1: join MEG trial tables to behaviour and compute model latent signals.",
    )
    trial_tables.add_argument("--subjects", nargs="+")
    trial_tables.add_argument("--n-jobs", dest="n_jobs", type=int, default=1)
    pca_cmd = state_space_commands.add_parser(
        "pca",
        help="Step 2: fit shared press-locked PCA, project locks/splits, and run replication.",
    )
    pca_cmd.add_argument("--n-jobs", dest="n_jobs", type=int, default=1)
    geometry_cmd = state_space_commands.add_parser(
        "geometry",
        help=(
            "Step 3: per-participant trajectory speed, separation, turn time, "
            "curvature, and tortuosity."
        ),
    )
    geometry_cmd.add_argument("--n-jobs", dest="n_jobs", type=int, default=1)

    # --- behavior ------------------------------------------------------------
    behavior = domains.add_parser("behavior", help="Behavior ingestion and analysis.")
    behavior_commands = behavior.add_subparsers(dest="behavior_command", required=True)

    ingest = behavior_commands.add_parser(
        "ingest",
        help="Parse TDMS runs into behavior derivatives.",
    )
    ingest.add_argument("--subjects", nargs="+")
    ingest.add_argument("--dry-run", dest="dry_run", action="store_true")

    analyze = behavior_commands.add_parser(
        "analyze", help="Compute subject behavioral summaries from staged TSV files."
    )
    analyze.add_argument("--subjects", nargs="+")

    characterization = behavior_commands.add_parser(
        "characterization",
        help="Stage 2b: behavioral characterization analyses over the staged trial-feature table.",
    )
    characterization.add_argument("--subjects", nargs="+")
    characterization.add_argument("--neural-metrics", dest="neural_metrics")

    ssm_fit = behavior_commands.add_parser(
        "ssm-fit", help="Stage 2b, sequential-sampling fit per subject."
    )
    ssm_fit.add_argument("--subjects", nargs="+")
    ssm_fit.add_argument("--conditions", nargs="+", choices=BEHAVIOR_ANALYSIS_CONDITIONS)
    ssm_fit.add_argument("--n-jobs", dest="n_jobs", type=int, default=1)

    ssm_evaluate = behavior_commands.add_parser(
        "ssm-evaluate", help="Evaluate complete Thura et al. mechanistic fits."
    )
    ssm_evaluate.add_argument("--subjects", nargs="+")
    ssm_evaluate.add_argument("--folds", type=int, default=3)
    ssm_evaluate.add_argument("--n-jobs", dest="n_jobs", type=int, default=1)
    ssm_evaluate_aggregate = behavior_commands.add_parser(
        "ssm-evaluate-aggregate",
        help="Validate and merge subject-array held-out evaluation diagnostics.",
    )
    ssm_evaluate_aggregate.add_argument("--folds", type=int, default=3)

    behavior_commands.add_parser(
        "ssm-aggregate",
        help="Validate and pool complete subject-level mechanistic SSM outputs only.",
    )

    ssm_recovery = behavior_commands.add_parser(
        "ssm-recovery", help="Run parameter/model recovery simulations."
    )
    ssm_recovery.add_argument("--repetitions", type=int, default=12)
    ssm_recovery.add_argument("--n-jobs", dest="n_jobs", type=int, default=1)
    ssm_recovery.add_argument("--repetition-index", type=int)
    behavior_commands.add_parser(
        "ssm-recovery-aggregate",
        help="Validate and merge all repetition-scoped recovery derivatives.",
    ).add_argument("--repetitions", type=int, default=12)

    ssm_robustness = behavior_commands.add_parser(
        "ssm-robustness", help="Run the prespecified solver and parameter-bound robustness grid."
    )
    ssm_robustness.add_argument("--n-jobs", dest="n_jobs", type=int, default=1)
    ssm_robustness.add_argument("--subjects", nargs="+")
    ssm_robustness.add_argument("--configuration")

    behavior_commands.add_parser(
        "ssm-robustness-aggregate",
        help="Validate and merge subject-by-configuration robustness outputs.",
    )
    behavior_commands.add_parser("subjects", help="Print the Stage 2b subject list, one per line.")

    # --- meg (frozen preprocessing and source reconstruction) ----------------
    meg = domains.add_parser("meg", help="MEG preprocessing, epoching, and source reconstruction.")
    meg_commands = meg.add_subparsers(dest="meg_command", required=True)

    stage_raw = meg_commands.add_parser("stage-raw", help="Stage 0: plan raw staging manifest.")
    stage_raw.add_argument("--subjects", nargs="+", required=True)

    apply_raw_staging_parser = meg_commands.add_parser(
        "apply-raw-staging", help="Stage 0: materialize BIDS tree from Stage 0 manifest."
    )
    apply_raw_staging_parser.add_argument("--subjects", nargs="+")
    apply_raw_staging_parser.add_argument("--manifest")

    preprocess = meg_commands.add_parser(
        "preprocess", help="Filter staged CTF recordings and apply DSS/ICA cleaning."
    )
    preprocess.add_argument("--subjects", nargs="+")
    preprocess.add_argument("--run")
    preprocess.add_argument("--condition")

    amplitudes = meg_commands.add_parser(
        "epoch-amplitudes", help="Per-epoch peak-to-peak on every magnetometer."
    )
    amplitudes.add_argument("--subjects", nargs="+", required=True)
    amplitudes.add_argument("--locks", nargs="+", choices=EPOCH_LOCKS, default=list(EPOCH_LOCKS))
    amplitudes.add_argument("--streams", nargs="+", choices=STREAMS, default=list(STREAMS))

    thresholds = meg_commands.add_parser(
        "epoch-thresholds", help="Cohort outlier threshold per stream, lock and magnetometer."
    )
    thresholds.add_argument("--subjects", nargs="+")
    thresholds.add_argument("--locks", nargs="+", choices=EPOCH_LOCKS, default=list(EPOCH_LOCKS))
    thresholds.add_argument("--streams", nargs="+", choices=STREAMS, default=list(STREAMS))

    epoch = meg_commands.add_parser(
        "epoch", help="Build event-locked epochs from cleaned recordings."
    )
    epoch.add_argument("--subjects", nargs="+", required=True)
    epoch.add_argument("--locks", nargs="+", choices=EPOCH_LOCKS, default=list(EPOCH_LOCKS))
    epoch.add_argument("--streams", nargs="+", choices=STREAMS, default=list(STREAMS))

    coreg = meg_commands.add_parser("coreg", help="Fit MEG-MRI transforms for staged subjects.")
    coreg.add_argument("--subjects", nargs="+")
    coreg.add_argument("--subjects-dir")
    coreg.add_argument("--output-root")

    source_models = meg_commands.add_parser(
        "source-models", help="Noise covariance, BEM and source space for selected subjects."
    )
    source_models.add_argument("--subjects", nargs="+", required=True)
    source_models.add_argument("--output-root")

    source = meg_commands.add_parser(
        "source", help="Forward model per recording and inverse operator per stream."
    )
    source.add_argument("--subjects", nargs="+", required=True)
    source.add_argument("--run")
    source.add_argument("--condition")
    source.add_argument("--streams", nargs="+", choices=STREAMS, default=list(STREAMS))
    source.add_argument("--output-root")

    band_power = meg_commands.add_parser(
        "band-power", help="Single-trial band power in source space for one run and stream."
    )
    band_power.add_argument("--subjects", nargs=1, required=True)
    band_power.add_argument("--run", required=True)
    band_power.add_argument("--condition", required=True)
    band_power.add_argument("--stream", choices=STREAMS, required=True)
    band_power.add_argument("--band", help="single band (theta, alpha, beta, gamma or highgamma)")
    band_power.add_argument(
        "--locks",
        nargs="+",
        choices=EPOCH_LOCKS,
        help="default: enter, go, decision, feedback",
    )
    band_power.add_argument(
        "--n-jobs", type=int, default=1, help="cores for filtering (default: 1)"
    )
    band_power.add_argument(
        "--induced",
        action="store_true",
        help="take every task event's response out first and write the second copy",
    )
    band_power.add_argument(
        "--source-root",
        help="read inverse operators from this root (default: bids_root)",
    )
    band_power.add_argument(
        "--output-root", help="write the region part under this root instead of the BIDS root"
    )
    band_power.add_argument(
        "--fsaverage-root",
        help="also write every trial's power on fsaverage under this root (about 24 TB for the cohort); "
        "empty for none",
    )

    beamformer_power = meg_commands.add_parser(
        "beamformer-power",
        help=(
            "Single-trial band power through band LCMV beamformers, "
            "for one subject, stream and band."
        ),
    )
    beamformer_power.add_argument("--subjects", nargs=1, required=True)
    beamformer_power.add_argument("--stream", choices=STREAMS, required=True)
    beamformer_power.add_argument("--band", required=True)
    beamformer_power.add_argument(
        "--source-root",
        help="read source models and forwards from this root (default: bids_root)",
    )
    beamformer_power.add_argument("--output-root")
    beamformer_power.add_argument("--n-jobs", type=int, default=1)
    beamformer_power.add_argument("--overwrite", action="store_true")
    beamformer_power.add_argument(
        "--locks",
        nargs="+",
        choices=EPOCH_LOCKS,
        help="default: enter, go, decision, feedback",
    )

    checks = meg_commands.add_parser(
        "checks",
        help="The report's cleaning checks for a subject (every staged run).",
    )
    checks.add_argument("--check", choices=["cleaning"], default="cleaning")
    checks.add_argument("--subjects", nargs="+", required=True)
    checks.add_argument("--output-root")

    band_power_means_fsaverage = meg_commands.add_parser(
        "band-power-means-fsaverage", help="Subject mean fsaverage band power per condition."
    )
    band_power_means_fsaverage.add_argument("--subjects", nargs="+", required=True)
    band_power_means_fsaverage.add_argument(
        "--streams", nargs="+", choices=STREAMS, default=list(STREAMS)
    )
    band_power_means_fsaverage.add_argument("--bands", nargs="+")
    band_power_means_fsaverage.add_argument("--locks", nargs="+", choices=EPOCH_LOCKS)
    band_power_means_fsaverage.add_argument("--fsaverage-root", required=True)
    band_power_means_fsaverage.add_argument("--output-root")
    band_power_means_fsaverage.add_argument("--induced", action="store_true")

    band_power_prepare = meg_commands.add_parser(
        "band-power-prepare", help="Build each subject's morph map with fsaverage."
    )
    band_power_prepare.add_argument("--subjects", nargs="+")

    band_power_tasks = meg_commands.add_parser(
        "band-power-tasks", help="Print one line per band-power job, for Slurm arrays."
    )
    band_power_tasks.add_argument("--subjects", nargs="+")
    band_power_tasks.add_argument("--streams", nargs="+", choices=STREAMS, default=list(STREAMS))

    erp = meg_commands.add_parser(
        "erp", help="Event-related fields per condition, in sensors and in source regions."
    )
    erp.add_argument("--subjects", nargs="+", required=True)
    erp.add_argument("--streams", nargs="+", choices=STREAMS, default=list(STREAMS))
    erp.add_argument("--locks", nargs="+", choices=EPOCH_LOCKS)
    erp.add_argument("--source-root")
    erp.add_argument("--output-root")

    band_power_means = meg_commands.add_parser(
        "band-power-means", help="Subject mean band power per condition and DT quintile."
    )
    band_power_means.add_argument("--subjects", nargs="+", required=True)
    band_power_means.add_argument("--streams", nargs="+", choices=STREAMS, default=list(STREAMS))
    band_power_means.add_argument("--locks", nargs="+", choices=EPOCH_LOCKS)
    band_power_means.add_argument("--induced", action="store_true")
    band_power_means.add_argument("--variant")
    band_power_means.add_argument("--output-root")

    band_power_merge = meg_commands.add_parser(
        "band-power-merge", help="Assemble a subject's band power from its run and band parts."
    )
    band_power_merge.add_argument("--subjects", nargs="+", required=True)
    band_power_merge.add_argument("--streams", nargs="+", choices=STREAMS, default=list(STREAMS))
    band_power_merge.add_argument("--locks", nargs="+", choices=EPOCH_LOCKS)
    band_power_merge.add_argument("--induced", action="store_true")
    band_power_merge.add_argument("--variant")
    band_power_merge.add_argument("--output-root")

    # --- analyze (cohort QC checks) ------------------------------------------
    analyze_dom = domains.add_parser("analyze", help="Cohort QC check summaries.")
    analysis_commands = analyze_dom.add_subparsers(dest="analysis_command", required=True)

    checks_group = analysis_commands.add_parser(
        "checks", help="Cohort summaries behind the report's MEG figures."
    )
    checks_group.add_argument("--subjects", nargs="+")
    checks_group.add_argument("--output-root")

    # --- report --------------------------------------------------------------
    report = domains.add_parser("report", help="Generate figures and summary tables.")
    report_commands = report.add_subparsers(dest="report_command", required=True)

    band_choice_report = report_commands.add_parser(
        "band-choice",
        help=(
            "Fit spectral peaks (computing missing sensor spectra if needed) "
            "and render the band-choice figure."
        ),
    )
    band_choice_report.add_argument("--streams", nargs="+", choices=STREAMS, default=list(STREAMS))
    band_choice_report.add_argument("--lock", choices=EPOCH_LOCKS, default=DEFAULT_FIT_LOCK)
    band_choice_report.add_argument(
        "--aperiodic", choices=APERIODIC_MODES, default=DEFAULT_APERIODIC_MODE
    )
    band_choice_report.add_argument("--subjects", nargs="+")
    band_choice_report.add_argument("--output-root")

    checks_report = report_commands.add_parser("checks", help="Render the report's MEG QC figures.")
    checks_report.add_argument(
        "--figures",
        nargs="+",
        default=["all"],
        choices=["all", "linenoise", "sensorspectra", "artifactlocked"],
    )
    checks_report.add_argument("--output-root")

    coreg_report = report_commands.add_parser(
        "coreg", help="Rebuild MEG-MRI coregistration QC figures."
    )
    coreg_report.add_argument("--subjects", nargs="+")
    coreg_report.add_argument("--output-root")
    coreg_report.add_argument("--subjects-dir")

    # --- deep-sources (simulation benchmark and leakage-test workflows) ------
    deep_sources = domains.add_parser(
        "deep-sources",
        help="Deep-source reconstruction benchmark and leakage-test workflows.",
    )
    deep_sources_commands = deep_sources.add_subparsers(
        dest="deep_sources_command", required=True
    )

    def _add_deep_worker_args(
        subparser: argparse.ArgumentParser,
        *,
        with_band: bool = False,
        with_benchmark_dir: bool = False,
    ) -> None:
        subparser.add_argument(
            "--subjects", nargs=1, required=True, help="Single subject ID."
        )
        subparser.add_argument(
            "--stream", required=True, choices=STREAMS, help="Cleaning stream."
        )
        if with_band:
            subparser.add_argument(
                "--band", required=True, choices=BAND_NAMES, help="Frequency band."
            )
        subparser.add_argument(
            "--out-dir", dest="out_dir", required=True, help="Output directory."
        )
        if with_benchmark_dir:
            subparser.add_argument(
                "--benchmark-dir",
                dest="benchmark_dir",
                help=(
                    "Verified read-only benchmark directory for SNR lookup "
                    "(default: project benchmark directory)."
                ),
            )
        subparser.add_argument(
            "--n-jobs",
            dest="n_jobs",
            type=int,
            default=1,
            help="Worker processes (-1 uses all CPUs).",
        )

    ds_injection = deep_sources_commands.add_parser(
        "benchmark-injection",
        help="Null blocks and deep-dipole injections (one subject, stream, and band).",
    )
    _add_deep_worker_args(ds_injection, with_band=True)

    ds_gmap = deep_sources_commands.add_parser(
        "benchmark-gamma-map",
        help="Evoked Gamma-MAP benchmark (one subject and stream).",
    )
    _add_deep_worker_args(ds_gmap)

    ds_controls = deep_sources_commands.add_parser(
        "benchmark-controls",
        help="Omitted-structure and nearest-cortex controls (one subject, stream, and band).",
    )
    _add_deep_worker_args(ds_controls, with_band=True)

    ds_bench_agg = deep_sources_commands.add_parser(
        "benchmark-aggregate",
        help="Pool benchmark outputs into report tables and figures.",
    )
    ds_bench_agg.add_argument(
        "--benchmark-dir",
        dest="benchmark_dir",
        help=(
            "Verified read-only benchmark directory "
            "(default: project benchmark directory)."
        ),
    )
    ds_bench_agg.add_argument(
        "--out-dir",
        dest="out_dir",
        required=True,
        help="Output directory for report/.",
    )
    ds_bench_agg.add_argument(
        "--subjects",
        nargs="+",
        help="Optional subject subset (default: full staged cohort).",
    )

    ds_leakage = deep_sources_commands.add_parser(
        "leakage-test",
        help="Leakage-prediction null calibration and sensitivity (one cell).",
    )
    _add_deep_worker_args(ds_leakage, with_band=True, with_benchmark_dir=True)

    ds_buried = deep_sources_commands.add_parser(
        "buried-cortex",
        help="Buried and medial cortex controls (one cell).",
    )
    _add_deep_worker_args(ds_buried, with_band=True, with_benchmark_dir=True)

    ds_leak_agg = deep_sources_commands.add_parser(
        "leakage-test-aggregate",
        help="Pool leakage-test and buried-cortex HDF5 files into report tables.",
    )
    ds_leak_agg.add_argument(
        "--out-dir",
        dest="out_dir",
        required=True,
        help="Leakage-test output directory.",
    )
    ds_leak_agg.add_argument(
        "--benchmark-dir",
        dest="benchmark_dir",
        help=(
            "Verified read-only benchmark directory "
            "(default: project benchmark directory)."
        ),
    )
    ds_leak_agg.add_argument(
        "--closed-loop-bands",
        dest="closed_loop_bands",
        nargs="*",
        default=(),
        choices=BAND_NAMES,
        help="Frequency bands to aggregate for the closed-loop suite (e.g. beta gamma).",
    )
    ds_leak_agg.add_argument(
        "--buried-cortex-bands",
        dest="buried_cortex_bands",
        nargs="*",
        default=(),
        choices=BAND_NAMES,
        help="Frequency bands to aggregate for the buried-cortex suite (e.g. beta theta).",
    )
    ds_leak_agg.add_argument(
        "--subjects",
        nargs="+",
        help="Optional subject subset (default: full staged cohort).",
    )

    ds_grid = deep_sources_commands.add_parser(
        "task-grid",
        help="Print Slurm array task count or one tab-separated (subject, stream, band) row.",
    )
    ds_grid.add_argument(
        "--stage",
        required=True,
        choices=(
            "benchmark-injection",
            "benchmark-gamma-map",
            "benchmark-controls",
            "leakage-test",
            "buried-cortex",
        ),
        help="Deep-sources array stage.",
    )
    ds_grid.add_argument(
        "--task-id",
        dest="task_id",
        type=int,
        help="Zero-based task index; omit to print total task count.",
    )
    ds_grid.add_argument(
        "--scope",
        choices=("all", "controls"),
        help="Subject scope override.",
    )
    ds_grid.add_argument(
        "--bands",
        nargs="+",
        choices=(*BAND_NAMES, "all"),
        help="Frequency bands override (or 'all').",
    )
    return parser


def _project_from_args(args: argparse.Namespace) -> ProjectConfig:
    project = ProjectConfig.from_toml(args.config)
    if getattr(args, "subjects_dir", None):
        return replace(project, subjects_dir=Path(args.subjects_dir))
    return project


_COMMAND_DEST: dict[str, str] = {
    "state-space": "state_space_command",
    "behavior": "behavior_command",
    "meg": "meg_command",
    "analyze": "analysis_command",
    "report": "report_command",
    "deep-sources": "deep_sources_command",
}


# --- state-space handlers ----------------------------------------------------


def _state_space_trial_tables(config: StateSpaceConfig, args: argparse.Namespace) -> object:
    from meg_tokens.workflows.trial_tables import build_trial_tables

    kwargs: dict[str, object] = {"config_path": args.config, "n_jobs": args.n_jobs}
    if args.subjects:
        kwargs["subjects"] = args.subjects
    return build_trial_tables(config, **kwargs)


def _state_space_pca(config: StateSpaceConfig, args: argparse.Namespace) -> object:
    from meg_tokens.workflows.state_space import fit_state_space_pca

    return fit_state_space_pca(config, config_path=args.config, n_jobs=args.n_jobs)


def _state_space_geometry(config: StateSpaceConfig, args: argparse.Namespace) -> object:
    from meg_tokens.workflows.geometry import compute_state_space_geometry

    return compute_state_space_geometry(config, config_path=args.config, n_jobs=args.n_jobs)


# --- behavior handlers -------------------------------------------------------


def _behavior_ingest(project: ProjectConfig, args: argparse.Namespace) -> object:
    from meg_tokens.workflows.behavior_ingest import ingest_behavior

    return ingest_behavior(project, subjects=args.subjects, dry_run=args.dry_run)


def _behavior_analyze(project: ProjectConfig, args: argparse.Namespace) -> object:
    from meg_tokens.workflows.behavior_analysis import analyze_behavior

    return analyze_behavior(project, subjects=args.subjects)


def _behavior_characterization(project: ProjectConfig, args: argparse.Namespace) -> object:
    from meg_tokens.workflows.behavior_characterization import analyze_behavior_characterization

    return analyze_behavior_characterization(
        project, subjects=args.subjects, neural_metrics_path=args.neural_metrics
    )


def _behavior_ssm_fit(project: ProjectConfig, args: argparse.Namespace) -> object:
    from meg_tokens.behavior.analyses.sequential_sampling import MECHANISTIC_MODELS
    from meg_tokens.workflows.sequential_sampling import fit_subject_sequential_sampling

    return fit_subject_sequential_sampling(
        project,
        subjects=args.subjects,
        n_jobs=args.n_jobs,
        models=MECHANISTIC_MODELS,
        conditions=args.conditions,
    )


def _behavior_ssm_evaluate(project: ProjectConfig, args: argparse.Namespace) -> object:
    from meg_tokens.workflows.sequential_sampling import evaluate_thura2012

    return evaluate_thura2012(
        project,
        subjects=args.subjects,
        folds=args.folds,
        n_jobs=args.n_jobs,
    )


def _behavior_ssm_evaluate_aggregate(project: ProjectConfig, args: argparse.Namespace) -> object:
    from meg_tokens.workflows.sequential_sampling import aggregate_mechanistic_evaluation

    return aggregate_mechanistic_evaluation(project, folds=args.folds)


def _behavior_ssm_aggregate(project: ProjectConfig, args: argparse.Namespace) -> object:
    from meg_tokens.workflows.sequential_sampling import aggregate_mechanistic_fits

    return aggregate_mechanistic_fits(project)


def _behavior_ssm_recovery(project: ProjectConfig, args: argparse.Namespace) -> object:
    from meg_tokens.workflows.sequential_sampling import run_recovery_stage

    return run_recovery_stage(
        project,
        repetitions=args.repetitions,
        repetition_index=args.repetition_index,
        n_jobs=args.n_jobs,
    )


def _behavior_ssm_recovery_aggregate(project: ProjectConfig, args: argparse.Namespace) -> object:
    from meg_tokens.workflows.sequential_sampling import aggregate_recovery_stage

    return aggregate_recovery_stage(project, repetitions=args.repetitions)


def _behavior_ssm_robustness(project: ProjectConfig, args: argparse.Namespace) -> object:
    from meg_tokens.workflows.sequential_sampling import run_robustness_stage

    return run_robustness_stage(
        project,
        subject=args.subjects[0] if args.subjects else None,
        configuration=args.configuration,
        n_jobs=args.n_jobs,
    )


def _behavior_ssm_robustness_aggregate(project: ProjectConfig, args: argparse.Namespace) -> object:
    from meg_tokens.workflows.sequential_sampling import aggregate_robustness_stage

    return aggregate_robustness_stage(project)


def _behavior_subjects(project: ProjectConfig, args: argparse.Namespace) -> object:
    from meg_tokens.workflows.sequential_sampling import selected_features

    _, _, subjects, _ = selected_features(project, None)
    for subject in subjects:
        print(subject)
    return None


# --- meg handlers ------------------------------------------------------------


def _meg_stage_raw(project: ProjectConfig, args: argparse.Namespace) -> object:
    from meg_tokens.workflows.raw_staging import plan_raw_staging

    result = plan_raw_staging(project, subjects=args.subjects)
    print(f"Manifest: {result.outputs[0]}")
    return None


def _meg_apply_raw_staging(project: ProjectConfig, args: argparse.Namespace) -> object:
    from meg_tokens.workflows.raw_staging import apply_raw_staging

    return apply_raw_staging(project, manifest_path=args.manifest, subjects=args.subjects)


def _meg_preprocess(project: ProjectConfig, args: argparse.Namespace) -> object:
    from meg_tokens.workflows.preprocessing import preprocess_run

    if args.run is None or not args.subjects or len(args.subjects) != 1:
        raise SystemExit("meg preprocess requires --subjects <one> --run <run>")
    return preprocess_run(
        project, RunSpec(subject=args.subjects[0], run=args.run, condition=args.condition)
    )


def _meg_epoch_amplitudes(project: ProjectConfig, args: argparse.Namespace) -> object:
    from meg_tokens.workflows.preprocessing import epoch_amplitude_subjects

    return epoch_amplitude_subjects(
        project,
        subjects=args.subjects,
        settings=EpochingConfig(locks=tuple(args.locks), streams=tuple(args.streams)),
    )


def _meg_epoch_thresholds(project: ProjectConfig, args: argparse.Namespace) -> object:
    from meg_tokens.workflows.preprocessing import epoch_thresholds

    return epoch_thresholds(
        project,
        subjects=args.subjects,
        settings=EpochingConfig(locks=tuple(args.locks), streams=tuple(args.streams)),
    )


def _meg_epoch(project: ProjectConfig, args: argparse.Namespace) -> object:
    from meg_tokens.workflows.preprocessing import epoch_subjects

    return epoch_subjects(
        project,
        subjects=args.subjects,
        settings=EpochingConfig(locks=tuple(args.locks), streams=tuple(args.streams)),
    )


def _meg_coreg(project: ProjectConfig, args: argparse.Namespace) -> object:
    from meg_tokens.workflows.coregistration import coregister_subjects

    return coregister_subjects(
        project,
        subjects=args.subjects,
        output_root=args.output_root,
    )


def _meg_source_models(project: ProjectConfig, args: argparse.Namespace) -> object:
    from meg_tokens.workflows.sources import source_models

    return source_models(project, subjects=args.subjects, output_root=args.output_root)


def _meg_source(project: ProjectConfig, args: argparse.Namespace) -> object:
    from meg_tokens.workflows.sources import source_operator_subjects, source_operators

    if args.run is None:
        return source_operator_subjects(
            project,
            subjects=args.subjects,
            streams=args.streams,
            output_root=args.output_root,
        )
    if len(args.subjects) != 1:
        raise SystemExit("--run narrows to a single recording, so it needs exactly one --subjects.")
    return source_operators(
        project,
        RunSpec(subject=args.subjects[0], run=args.run, condition=args.condition),
        streams=args.streams,
        output_root=args.output_root,
    )


def _meg_band_power(project: ProjectConfig, args: argparse.Namespace) -> object:
    from meg_tokens.workflows.band_power import band_power_run

    if args.band and args.band not in BANDS:
        raise SystemExit(f"--band must be among {', '.join(BANDS)}; got {args.band}")
    bands = [args.band] if args.band else list(BANDS)
    return band_power_run(
        project,
        RunSpec(subject=args.subjects[0], run=args.run, condition=args.condition),
        stream=args.stream,
        bands=bands,
        locks=args.locks or EPOCH_LOCKS,
        fsaverage_root=args.fsaverage_root or None,
        source_root=args.source_root,
        output_root=args.output_root,
        n_jobs=args.n_jobs,
        induced=args.induced,
    )


def _meg_beamformer_power(project: ProjectConfig, args: argparse.Namespace) -> object:
    from meg_tokens.workflows.beamformer_power import subject_band

    if args.band not in BANDS:
        raise SystemExit(f"--band must be among {', '.join(BANDS)}; got {args.band}")
    return subject_band(
        project,
        args.subjects[0],
        stream=args.stream,
        band=args.band,
        source_root=args.source_root,
        output_root=args.output_root,
        n_jobs=args.n_jobs,
        overwrite=args.overwrite,
        locks=args.locks or EPOCH_LOCKS,
    )


def _meg_checks(project: ProjectConfig, args: argparse.Namespace) -> object:
    from meg_tokens.workflows.checks import cleaning_checks

    return [
        cleaning_checks(project, subject, output_root=args.output_root) for subject in args.subjects
    ]


def _meg_band_power_means_fsaverage(project: ProjectConfig, args: argparse.Namespace) -> object:
    from meg_tokens.workflows.band_power import band_power_means_fsaverage

    unknown = sorted(set(args.bands or ()) - set(BANDS))
    if unknown:
        raise SystemExit(f"--bands must be among {', '.join(BANDS)}, got {unknown}")
    return [
        band_power_means_fsaverage(
            project,
            subject,
            stream=stream,
            band=band,
            locks=args.locks or EPOCH_LOCKS,
            fsaverage_root=args.fsaverage_root,
            output_root=args.output_root,
            induced=args.induced,
        )
        for subject in args.subjects
        for stream in args.streams
        for band in args.bands or BANDS
    ]


def _meg_band_power_prepare(project: ProjectConfig, args: argparse.Namespace) -> object:
    from meg_tokens.meg.band_power import prepare_morph_map
    from meg_tokens.meg.meg_bids import staged_subjects

    for subject in args.subjects or staged_subjects(project.bids_root):
        print(prepare_morph_map(subject, project.subjects_dir))
    return None


def _meg_band_power_tasks(project: ProjectConfig, args: argparse.Namespace) -> object:
    from meg_tokens.meg.meg_bids import staged_subjects, task_meg_sessions

    for subject in args.subjects or staged_subjects(project.bids_root):
        for run, _ in task_meg_sessions(project.bids_root, subject, task=project.task):
            for stream in args.streams:
                for band in BANDS:
                    print(subject, run.run, condition_key(run.condition), stream, band)
    return None


def _meg_erp(project: ProjectConfig, args: argparse.Namespace) -> object:
    from meg_tokens.workflows.evoked import evoked_subject

    return [
        evoked_subject(
            project,
            subject,
            stream=stream,
            locks=args.locks or EPOCH_LOCKS,
            source_root=args.source_root,
            output_root=args.output_root,
        )
        for subject in args.subjects
        for stream in args.streams
    ]


def _meg_band_power_means(project: ProjectConfig, args: argparse.Namespace) -> object:
    from meg_tokens.workflows.band_power import band_power_means

    return [
        band_power_means(
            project,
            subject,
            stream=stream,
            locks=args.locks or EPOCH_LOCKS,
            induced=args.induced,
            variant=args.variant,
            output_root=args.output_root,
        )
        for subject in args.subjects
        for stream in args.streams
    ]


def _meg_band_power_merge(project: ProjectConfig, args: argparse.Namespace) -> object:
    from meg_tokens.workflows.band_power import band_power_merge

    return [
        band_power_merge(
            project,
            subject,
            stream=stream,
            locks=args.locks or EPOCH_LOCKS,
            induced=args.induced,
            variant=args.variant,
            output_root=args.output_root,
        )
        for subject in args.subjects
        for stream in args.streams
    ]


# --- analyze / report handlers -----------------------------------------------


def _analyze_checks(project: ProjectConfig, args: argparse.Namespace) -> object:
    from meg_tokens.workflows.checks import checks_group

    return checks_group(project, subjects=args.subjects, output_root=args.output_root)


def _report_band_choice(project: ProjectConfig, args: argparse.Namespace) -> object:
    from meg_tokens.reports.bands import render_band_choice
    from meg_tokens.workflows.spectral import band_choice

    settings = BandChoiceConfig(lock=args.lock, aperiodic=args.aperiodic)
    for stream in args.streams:
        band_choice(
            project,
            stream=stream,
            settings=settings,
            subjects=args.subjects,
            output_root=args.output_root,
        )
    return render_band_choice(
        project, streams=args.streams, settings=settings, output_root=args.output_root
    )


def _report_checks(project: ProjectConfig, args: argparse.Namespace) -> object:
    from meg_tokens.reports.meg_checks import FIGURES, render_checks

    figures = list(FIGURES) if "all" in args.figures else args.figures
    return render_checks(project, figures=figures, output_root=args.output_root)


def _report_coreg(project: ProjectConfig, args: argparse.Namespace) -> object:
    from meg_tokens.reports.coregistration import render_coregistration_qc

    return render_coregistration_qc(project, subjects=args.subjects, output_root=args.output_root)


# --- deep-sources handlers ---------------------------------------------------


def _deep_sources_benchmark_injection(
    project: ProjectConfig, args: argparse.Namespace
) -> object:
    from meg_tokens.workflows.deep_sources_benchmark import run_injection_subject_band

    return run_injection_subject_band(
        project,
        subject=args.subjects[0],
        stream=args.stream,
        band=args.band,
        out_dir=args.out_dir,
        n_jobs=args.n_jobs,
    )


def _deep_sources_benchmark_gamma_map(
    project: ProjectConfig, args: argparse.Namespace
) -> object:
    from meg_tokens.workflows.deep_sources_benchmark import run_gamma_map_subject

    return run_gamma_map_subject(
        project,
        subject=args.subjects[0],
        stream=args.stream,
        out_dir=args.out_dir,
        n_jobs=args.n_jobs,
    )


def _deep_sources_benchmark_controls(
    project: ProjectConfig, args: argparse.Namespace
) -> object:
    from meg_tokens.workflows.deep_sources_benchmark import run_controls_subject_band

    return run_controls_subject_band(
        project,
        subject=args.subjects[0],
        stream=args.stream,
        band=args.band,
        out_dir=args.out_dir,
        n_jobs=args.n_jobs,
    )


def _deep_sources_benchmark_aggregate(
    project: ProjectConfig, args: argparse.Namespace
) -> object:
    from meg_tokens.analysis.deep_sources_simulation import default_benchmark_dir
    from meg_tokens.workflows.deep_sources_benchmark import aggregate_benchmark

    benchmark_dir = args.benchmark_dir or default_benchmark_dir(project.bids_root)
    return aggregate_benchmark(
        benchmark_dir,
        args.out_dir,
        subjects=args.subjects,
        bids_root=project.bids_root,
    )


def _deep_sources_leakage_test(
    project: ProjectConfig, args: argparse.Namespace
) -> object:
    from meg_tokens.analysis.deep_sources_simulation import default_benchmark_dir
    from meg_tokens.workflows.deep_sources_leakage_test import run_leakage_test_subject_band

    benchmark_dir = args.benchmark_dir or default_benchmark_dir(project.bids_root)
    return run_leakage_test_subject_band(
        project,
        subject=args.subjects[0],
        stream=args.stream,
        band=args.band,
        out_dir=args.out_dir,
        benchmark_dir=benchmark_dir,
        n_jobs=args.n_jobs,
    )


def _deep_sources_buried_cortex(
    project: ProjectConfig, args: argparse.Namespace
) -> object:
    from meg_tokens.analysis.deep_sources_simulation import default_benchmark_dir
    from meg_tokens.workflows.deep_sources_leakage_test import run_buried_cortex_subject_band

    benchmark_dir = args.benchmark_dir or default_benchmark_dir(project.bids_root)
    return run_buried_cortex_subject_band(
        project,
        subject=args.subjects[0],
        stream=args.stream,
        band=args.band,
        out_dir=args.out_dir,
        benchmark_dir=benchmark_dir,
        n_jobs=args.n_jobs,
    )


def _deep_sources_leakage_test_aggregate(
    project: ProjectConfig, args: argparse.Namespace
) -> object:
    from meg_tokens.analysis.deep_sources_simulation import default_benchmark_dir
    from meg_tokens.workflows.deep_sources_leakage_test import aggregate_leakage_test

    benchmark_dir = args.benchmark_dir or (
        default_benchmark_dir(project.bids_root) if args.closed_loop_bands else None
    )
    return aggregate_leakage_test(
        args.out_dir,
        closed_loop_bands=args.closed_loop_bands,
        buried_cortex_bands=args.buried_cortex_bands,
        benchmark_dir=benchmark_dir,
        subjects=args.subjects,
        bids_root=project.bids_root,
    )


def _deep_sources_task_grid(project: ProjectConfig, args: argparse.Namespace) -> object:
    from meg_tokens.workflows.deep_sources_benchmark import benchmark_task_grid

    tasks = benchmark_task_grid(
        args.stage,
        bids_root=project.bids_root,
        scope=args.scope,
        bands=args.bands,
    )
    if args.task_id is None:
        print(len(tasks))
        return None
    if args.task_id < 0 or args.task_id >= len(tasks):
        raise ValueError(
            f"--task-id {args.task_id} out of range [0, {len(tasks) - 1}]"
        )
    print("\t".join(tasks[args.task_id]))
    return None


_HANDLERS: dict[tuple[str, str], Handler] = {
    ("state-space", "trial-tables"): _state_space_trial_tables,
    ("state-space", "pca"): _state_space_pca,
    ("state-space", "geometry"): _state_space_geometry,
    ("behavior", "ingest"): _behavior_ingest,
    ("behavior", "analyze"): _behavior_analyze,
    ("behavior", "characterization"): _behavior_characterization,
    ("behavior", "ssm-fit"): _behavior_ssm_fit,
    ("behavior", "ssm-evaluate"): _behavior_ssm_evaluate,
    ("behavior", "ssm-evaluate-aggregate"): _behavior_ssm_evaluate_aggregate,
    ("behavior", "ssm-aggregate"): _behavior_ssm_aggregate,
    ("behavior", "ssm-recovery"): _behavior_ssm_recovery,
    ("behavior", "ssm-recovery-aggregate"): _behavior_ssm_recovery_aggregate,
    ("behavior", "ssm-robustness"): _behavior_ssm_robustness,
    ("behavior", "ssm-robustness-aggregate"): _behavior_ssm_robustness_aggregate,
    ("behavior", "subjects"): _behavior_subjects,
    ("meg", "stage-raw"): _meg_stage_raw,
    ("meg", "apply-raw-staging"): _meg_apply_raw_staging,
    ("meg", "preprocess"): _meg_preprocess,
    ("meg", "coreg"): _meg_coreg,
    ("meg", "epoch-amplitudes"): _meg_epoch_amplitudes,
    ("meg", "epoch-thresholds"): _meg_epoch_thresholds,
    ("meg", "epoch"): _meg_epoch,
    ("meg", "source-models"): _meg_source_models,
    ("meg", "source"): _meg_source,
    ("meg", "band-power"): _meg_band_power,
    ("meg", "beamformer-power"): _meg_beamformer_power,
    ("meg", "band-power-merge"): _meg_band_power_merge,
    ("meg", "band-power-tasks"): _meg_band_power_tasks,
    ("meg", "erp"): _meg_erp,
    ("meg", "band-power-means"): _meg_band_power_means,
    ("meg", "band-power-prepare"): _meg_band_power_prepare,
    ("meg", "checks"): _meg_checks,
    ("meg", "band-power-means-fsaverage"): _meg_band_power_means_fsaverage,
    ("analyze", "checks"): _analyze_checks,
    ("report", "band-choice"): _report_band_choice,
    ("report", "checks"): _report_checks,
    ("report", "coreg"): _report_coreg,
    ("deep-sources", "benchmark-injection"): _deep_sources_benchmark_injection,
    ("deep-sources", "benchmark-gamma-map"): _deep_sources_benchmark_gamma_map,
    ("deep-sources", "benchmark-controls"): _deep_sources_benchmark_controls,
    ("deep-sources", "benchmark-aggregate"): _deep_sources_benchmark_aggregate,
    ("deep-sources", "leakage-test"): _deep_sources_leakage_test,
    ("deep-sources", "buried-cortex"): _deep_sources_buried_cortex,
    ("deep-sources", "leakage-test-aggregate"): _deep_sources_leakage_test_aggregate,
    ("deep-sources", "task-grid"): _deep_sources_task_grid,
}


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Execute one workflow command."""
    mne.set_log_level("ERROR")
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "subjects", None):
        try:
            args.subjects = [normalize_subject_id(s) for s in args.subjects]
        except ValueError as error:
            parser.error(str(error))
    command = getattr(args, _COMMAND_DEST[args.domain])
    try:
        cfg = (
            StateSpaceConfig.from_toml(args.config)
            if args.domain == "state-space"
            else _project_from_args(args)
        )
        result = _HANDLERS[(args.domain, command)](cfg, args)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    if hasattr(result, "outputs"):
        outputs = result.outputs
    elif isinstance(result, dict):
        outputs = result.values()
    elif isinstance(result, (str, Path)):
        outputs = (result,)
    elif result is None:
        outputs = ()
    else:
        outputs = result
    for output in outputs:
        print(output)
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised as a subprocess
    raise SystemExit(main())
