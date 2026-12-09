# MEG Tokens Task Analysis (DDM Project)

Analysis library for decision-making dynamics on the **Tokens Task** with MEG. `archive/` iEEG notebooks are out of scope.

## Project Structure

*   **`meg_tokens/`**: package.
    *   `core/`: shared constants (bands, locks, query definitions, analysis defaults),
        subject/run identifiers, project config, workflow result models.
    *   `behavior/`: TDMS parsing, behavioral metrics.
    *   `meg/`: raw staging, coregistration, two-stream preprocessing (DSS and ICA),
        epoching, source localization, band-power extraction.
    *   `analysis/`: trial-table/model-latent joining, PCA (`coco-pipe`), trajectory
        geometry (`coco-pipe`), band-choice spectral analysis.
    *   `workflows/`: filesystem-aware processing and state-space analysis stages.
    *   `reports/`: MEG-check, coregistration, and band-choice figures.
    *   `cli/`: the `meg-tokens` command.
    *   `io/`: BIDS derivative layout (`DerivativeLayout`) and state-space run layout
        (`StateSpaceLayout`).
*   **`tests/`**: unit tests.
*   **`docs/`**: [`behavior.md`](docs/behavior.md) (behavioral results, figures and their conventions), [`meg.md`](docs/meg.md) (MEG pipeline specification, deviations from the paper, open decisions, alignment QC and subject exclusion), [`data_contract.md`](docs/data_contract.md) (persisted data and metadata).
*   **`pyproject.toml`**: package metadata/deps.
*   **`archive/`**: raw scripts copied from the external drives -- `DDM_scripts/` (`scripts_new/` Python/Jupyter + `matlab_scripts/`), `DDM_analysis_scripts/` (Jupyter, from `DDM/scripts/`).

Dependencies point down this list and never back up: `core` → `io` → domain
packages (`behavior`, `meg`, `analysis`, `reports`) → `workflows` → `cli`.
The CLI holds no scientific calculation or derivative naming; domain modules
never import workflows or the CLI. There are no `utils` modules.

## Pipeline Execution Flow & Module Map

Module map, in pipeline order. Stage numbers live only under
[Running the Pipeline](#running-the-pipeline-cli).

| Stage | Module | Purpose |
| :--- | :--- | :--- |
| **Raw BIDSification** | [`raw_staging.py`](meg_tokens/meg/raw_staging.py), [`meg_bids.py`](meg_tokens/meg/meg_bids.py), [`anat_bids.py`](meg_tokens/meg/anat_bids.py), [`tdms_bids.py`](meg_tokens/behavior/tdms_bids.py) | Identifies which raw session is which run, then stages the whole raw layer: `BIDS/sub-*/{meg,beh,anat}` and `sub-emptyroom`. |
| **Behavioral Log Parsing** | [`classification.py`](meg_tokens/behavior/classification.py), [`schema.py`](meg_tokens/behavior/schema.py), [`behavior_ingest.py`](meg_tokens/workflows/behavior_ingest.py) | Reads the staged raw behavior, infers trial classes, validates the Stage 1 contract, and writes behavior derivatives. |
| **Behavioral Metrics Extraction** | [`features.py`](meg_tokens/behavior/features.py) and [`performance.py`](meg_tokens/behavior/analyses/performance.py) | Computes choice RTs, accuracy, difficulty levels, and behavioral summaries. |
| **Behavioral Characterization Analyses** | [`behavior_characterization.py`](meg_tokens/workflows/behavior_characterization.py) and [`behavior/analyses/`](meg_tokens/behavior/analyses) | Runs the full analysis battery described in `docs/behavior.md` over the trial-feature table: distributions, design/session effects, evidence, criterion scale, individual differences, and more. |
| **Behavioral Reporting** | [`behavior_figure1.py`](scripts/behavior_figure1.py) and [`behavior_figures.py`](scripts/behavior_figures.py) | Builds Figure 1, Supplementary Figures S1–S2, and Supplementary Table 1 from the group derivatives. |
| **MEG Preprocessing** | [`preprocessing.py`](meg_tokens/meg/preprocessing.py) | One shared trunk per recording (compensation, ZapLine, band-pass, bad channels and segments), then two cleaners -- DSS and ICA -- each persisted with its artifact estimate. |
| **Epoch Extraction & Event Alignment** | [`epoching.py`](meg_tokens/meg/epoching.py) | Pairs go cues with behavioral trials and cuts padded epochs around four locks. |
| **Neural Source Localization** | [`sources.py`](meg_tokens/meg/sources.py) | Computes noise covariance, BEM models, sets up source spaces, and applies minimum-norm inverses. |
| **Source-Space Time-Frequency Power** | [`band_power.py`](meg_tokens/meg/band_power.py), [`workflows/band_power.py`](meg_tokens/workflows/band_power.py) | Extracts Hilbert band-power envelopes in HCP-MMP1 regions and fsaverage surface space. |
| **State-Space Group Analyses** | [`analysis/`](meg_tokens/analysis), [`workflows/trial_tables.py`](meg_tokens/workflows/trial_tables.py), [`workflows/state_space.py`](meg_tokens/workflows/state_space.py), [`workflows/geometry.py`](meg_tokens/workflows/geometry.py) | Joins trial tables with behavioral model signals, fits shared-basis PCA, and computes per-participant trajectory geometry via `coco-pipe`. |

## 💾 Data Locations

> [!NOTE]
> Raw data lives outside this repo.

Data root `meg-tokens`:

*   **`raw/`** — raw CTF sessions (`.ds`), `NOISE_noise_*.ds` empty-room, headshapes, fiducial
    photos. Read-only; only copied into `BIDS/` (`meg-tokens meg stage-raw`).
*   **`tdms/`** — LabVIEW behavioral logs, all 32 subjects (`H1`-`H32`).
*   **`BIDS/`** — Stage 0's raw layer (`sub-*/meg`, `sub-*/beh`, `sub-*/anat`,
    `sub-emptyroom`) + `BIDS/derivatives/`.
*   **`IRM/`** — FreeSurfer `recon-all` output (30/32; H07, H10 missing). Default
    `subjects_dir` (`data_root/IRM`); override in the project TOML.

`data_root` set once in a TOML ([`config/tokens.toml.template`](config/tokens.toml.template)),
passed via `--config`; `raw_meg_root`/`behavior_root`/`bids_root`/`subjects_dir` derive from it.
Relative paths resolve from the config file's location.


## Machines, environments, and execution rules

Two machines run this project, and the differences between them have caused
real failures. Read this before running anything on the cluster.

### `fir` (Alliance cluster)

Checkout `~/meg-tokens`, data root `/scratch/hamza97/meg-tokens` (fsaverage
means live under `/project/rrg-kjerbi/hamza97/meg-tokens/BIDS/derivatives`). The venv is a
**real directory** at `~/meg-tokens/.venv` (not a symlink):

```bash
module load StdEnv/2023 python/3.13
python -m venv .venv
./.venv/bin/pip install -e '.[modeling,dev]'
```

Python 3.12 is the floor (`coco-pipe` requires >=3.12; `coco-pipe`, pinned at
`3eb7ee1`, also requires `mne-bids>=0.21`) and 3.13 is what the desktop and
`fir` run.

Two traps worth stating plainly:

- **`uv` is not available on `fir`**, so `uv.lock` is unusable there. Install
  from `pyproject.toml` with pip.
- **`pyddm` lives in the `modeling` extra.** A bare `pip install -e .` yields an
  environment that imports fine and cannot fit a single model.

### Configuration

**`tokens.toml` is per machine and gitignored. Never sync it.** The desktop's
`data_root` is `/media/karim/Hamza/meg-tokens`; the cluster's is
`/scratch/hamza97/meg-tokens`.

### Syncing between checkouts

**Never use a deleting rsync, `git reset`, or a force-overwrite against either
checkout.** Inspect both local and remote `git status` first — the cluster
carries its own untracked `logs/`, and losing those costs a re-derivation.

### Where each stage runs

- **Figure regeneration is local**, from the copied group derivatives:
  `python scripts/behavior_figures.py <data_root> <predictive_dir> <out_dir>`.
- **Characterization and model fitting run on the cluster**, against the full
  data, **through Slurm on a compute node — never on a login node**.
- Cluster command pattern: `./.venv/bin/meg-tokens --config tokens.toml <command>`
  from inside `~/meg-tokens`.

### Stage ordering for the sequential-sampling models

`ssm-aggregate` is the sole writer of every `ssm*` group derivative;
`behavior characterization` neither reads nor writes `ssm*` tables, so the run
order between the two is independent. A characterization-only run produces no
`ssm*` group table, so the model-comparison figures need `ssm-fit` and
`ssm-aggregate` to have run first.

Recovery is the exception to "copy the group derivatives down and re-run
locally". `ssm-recovery-aggregate` merges twelve repetition-scoped tables that
only the cluster array writes, and merging a *partial* or *stale* set silently
replaces the published `ssmparameterrecovery` / `ssmmodelrecovery` tables with
results from a different simulation. The desktop deliberately keeps only the
merged tables, so the command fails naming the missing repetition instead of
producing a plausible wrong answer. Run the merge where the repetitions are.

### Verifying the write-up against the derivatives

`scripts/verify/` holds six scripts that assert every number
`docs/behavior.md` quotes against the derivative it came from. They read
`data_root` from this checkout's `tokens.toml`, so they run unchanged on any
machine where the data is configured:

```bash
python -m scripts.verify.verify_act2_doc     # SPD and criterion scale
python -m scripts.verify.verify_f11_doc      # early evidence
python -m scripts.verify.verify_f12_doc      # reverse correlation
python -m scripts.verify.verify_ssm_doc      # sequential-sampling models
python -m scripts.verify.verify_act4_doc     # post-error slowing and choice history
python -m scripts.verify.verify_act5_doc     # individual differences
```

Run them after any derivative regeneration.

## Running the Pipeline (CLI)

`meg-tokens` is the supported execution API; every stage also has a callable workflow
function under `meg_tokens.workflows`.

### Stage 0: Raw BIDSification
Plans the raw layer per subject (MEG runs, empty-room, headshape, anat) into a reviewable
manifest. Reads `raw/`, `tdms/`, `subjects_dir`; no Stage 1 dependency; never touches `BIDS/`:
```bash
meg-tokens --config tokens.toml meg stage-raw --subjects H01 H02
```

Matching: **inter-trial-interval fingerprint** — logged `nInitialTime` gaps vs. real MEG
trial-start pulse gaps, the same physical intervals on two unrelated clocks. Accepted only
within an error threshold and a margin over the runner-up, with no session claimed twice;
otherwise `review`.

Resolve a flagged row: edit the manifest's `source_path`/`action`, re-run
`apply-raw-staging` (applies the manifest as saved, never recomputes). Applying copies staged
rows into `BIDS/sub-*/{meg,beh,anat}` and `BIDS/sub-emptyroom`; originals under `raw/`,
`tdms/`, `IRM/` are untouched:
```bash
meg-tokens --config tokens.toml meg apply-raw-staging --subjects H01 H02
```

### Stage 1: Behavioral Log Parsing
Builds trial tables from `BIDS/sub-*/beh/` (trial-class inference + validation). Requires
Stage 0.
```bash
meg-tokens --config tokens.toml behavior ingest
```

### Stage 2: Behavioral Metrics Extraction
Computes subject summaries, paired group statistics, and the trial-level
MEG-joinable feature table from Stage 1's staged TSV files:

```bash
meg-tokens --config tokens.toml behavior analyze
```

### Stage 2b: Behavioral Characterization Analyses
Runs the full battery of behavioral analyses described in `docs/behavior.md`
over Stage 2's trial-feature table — distributions, condition × class effects, session
drift, lapses, continuous evidence, criterion scale, reverse
correlation, conditional accuracy, trial history, and individual differences.
Each writes its own group derivative; the results on the current dataset, and
the figures built from them, are reported in `docs/behavior.md`. Requires
Stage 2 to have run first:

```bash
meg-tokens --config tokens.toml behavior characterization
```


### Stage 3: MEG Preprocessing
Builds one shared trunk per staged CTF recording (compensation, ZapLine,
0.5–150 Hz, bad channels and segments), then cleans it with DSS and with ICA
and writes both `proc-<stream>` derivatives for one subject and run. The
specification is `docs/meg.md`:
```bash
meg-tokens --config tokens.toml meg preprocess --subjects H01 --run Slow1
```

### Stage 4: Epoch Extraction & Event Alignment
Cuts the Fast and Slow runs of both Stage 3 streams into epochs around the go cue, the
button press, the feedback, and the decision, with the trial features as metadata; `--locks`
and `--streams` narrow the run. Outlier epochs are dropped against thresholds from the whole
cohort, so the amplitudes of every subject and the cohort thresholds are computed first:
```bash
meg-tokens --config tokens.toml meg epoch-amplitudes --subjects H01 H02
meg-tokens --config tokens.toml meg epoch-thresholds
meg-tokens --config tokens.toml meg epoch --subjects H01 H02
```

### Stage 5: Behavioral Figures
Generates model-predicted behavioral checks (`scripts/ssm_predictive_checks.py`) and builds
Figure 1 (via `scripts/behavior_figure1.py`), Supplementary Figures S1–S2, and Supplementary
Table 1 from the group derivatives:
```bash
python scripts/ssm_predictive_checks.py <trialfeatures.tsv> <ssmcomparison.tsv> <predictive_dir>
python scripts/behavior_figures.py <data_root> <predictive_dir> <out_dir>
```

### Stages 6 onward: checks, band choice, and state-space analyses

`report band-choice` regenerates the cohort's sensor-spectra band-choice results and figures
(specparam group report and band-edge figures) in one command (`scripts/band_choice.sh`).

`meg checks`, `analyze checks` and `report checks` measure what the cleaning
does (line noise, clean spectra, artifact-locked averages) and draw the report's
MEG figures beside the behavioural ones (`docs/meg.md`, Checks); on `fir`
through `scripts/checks_array.sh` and `scripts/checks.sh`.

## State-space analysis pipeline

One TOML file specifies a state-space analysis run
([`config/state_space.toml.template`](config/state_space.toml.template)).
Every step reads the previous step's outputs and writes only under `output_root`,
alongside a copy of the config and a `<step>_provenance.json` record (git commits,
package versions, timings, and run-health counts). Upstream MEG derivatives
(`/scratch/hamza97/meg-tokens/BIDS/derivatives`, with fsaverage means under
`/project/rrg-kjerbi/hamza97/meg-tokens/BIDS/derivatives`) and behavioral
derivatives are never modified. Omitting `subjects` discovers participants with
staged MEG via `meg_bids.staged_subjects`, which delegates to
`mne_bids.get_entity_vals(bids_root, "subject", ignore_subjects="emptyroom",`
`ignore_datatypes=("beh", "anat"))` (returning all 32 staged participants
`H01`–`H32` on `fir`), and stops with a missing-file error if a discovered
participant lacks band power.

Fit, 12-class, and error groups are defined as MNE-style metadata query strings
in `meg_tokens/core/constants.py` (`FIT_GROUP_QUERIES` for the 4 speed ×
choice-side fit groups, `TWELVE_CONDITION_QUERIES`,
`ERROR_EVIDENCE_SIDE_QUERIES`, and `ERROR_CHOSEN_SIDE_QUERIES`, each including
`primary_analysis_eligible == True` and using `Fast`/`Slow` condition labels).
Steps 2–3 evaluate them with `trials.query` or `DataContainer.select`, and build
decision-time quintiles with `build_quintile_groups` (`pd.qcut`). Step 2
(`state-space pca`) computes pre-go `db_run` linear baselines once per
participant with `DataContainer.aggregate` by `(condition, run)`, reads each
band once into a `DataContainer`, aggregates split means directly in xarray
(`float64`), stores projected split scores (`*_scores`) in `float64` while
keeping `single_trials` in `float32`, and checks leave-one-participant-out and
split-half stability on the leading `top_k` (default `4`) components. Step 3
(`state-space geometry`) reads condition means directly from Step 2's
`projections/<lock>/fit_scores`, smooths with
`smooth_sigmas_ms = (25.0, 10.0, 50.0)` (first value primary), and writes
curvature, turning angle, and tortuosity under `mean_curvature`,
`mean_turning_angle`, and `tortuosity`.

### Default specification (DSS × total sLORETA, 4 groups, `db_run`, 20 PCs, HCP-MMP1 regions)

Create `state_space.toml` with the three paths (all analysis settings default to
this specification, including `n_components = 20`, `top_k = 4`, and
`smooth_sigmas_ms = [25.0, 10.0, 50.0]`):

```toml
[paths]
bids_root = "/scratch/hamza97/meg-tokens/BIDS"
behavior_root = "/scratch/hamza97/meg-tokens/BIDS"
output_root = "/scratch/hamza97/meg-tokens/BIDS/derivatives/state_space"
```

Run steps 1–3 on the cluster via Slurm (`scripts/state_space.sh`, sized to
`--mem=16G`, verifies that the `meg-tokens` and `coco-pipe` packages installed
in the venv match the expected clean commits):

```bash
mkdir -p logs
EXPECTED_COMMIT=$(git rev-parse HEAD) COCO_PIPE_EXPECTED_COMMIT=<coco-pipe-sha> \
    sbatch scripts/state_space.sh \
    /scratch/hamza97/meg-tokens/BIDS/derivatives/state_space/state_space.toml
```

Or run one step at a time (each command takes the same TOML file):

```bash
meg-tokens --config state_space.toml state-space trial-tables
meg-tokens --config state_space.toml state-space pca
meg-tokens --config state_space.toml state-space geometry
```

### Example variant (ICA stream with `log10` power)

Override only the settings that change and point `output_root` to a separate run folder:

```toml
[paths]
bids_root = "/scratch/hamza97/meg-tokens/BIDS"
behavior_root = "/scratch/hamza97/meg-tokens/BIDS"
output_root = "/scratch/hamza97/meg-tokens/BIDS/derivatives/state_space_ica_log10"

[data]
stream = "ica"

[pca]
measure = "log10"
top_k = 6

[geometry]
smooth_sigmas_ms = [10.0, 25.0, 50.0]
```

Then submit the same launcher:

```bash
mkdir -p logs
EXPECTED_COMMIT=$(git rev-parse HEAD) COCO_PIPE_EXPECTED_COMMIT=<coco-pipe-sha> \
    sbatch scripts/state_space.sh \
    /scratch/hamza97/meg-tokens/BIDS/derivatives/state_space_ica_log10/ica_log10.toml
```
