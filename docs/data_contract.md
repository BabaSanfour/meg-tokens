# MEG Tokens Data Contract

MEG and behavioral analysis pipeline using modern MNE-Python,
BIDS/MNE-BIDS-style derivatives, and explicit analysis tensors.

## Rules

- Real project inputs only; nothing generates fake MEG, source or behavior data.
- Missing inputs raise an error naming the required file.
- Modern MNE/scientific-Python APIs over step-by-step ports, where they
  preserve the same scientific behavior.
- MEG in MNE-native formats under a BIDS derivatives root; behavior as `.tsv`
  with JSON sidecars. No `.mat`, `.h5`, or undocumented pickles.
- Tables are read with pandas' default parser, which can alter the last bit of
  a float on round-trip.

## Behavioral module boundaries

One dependency direction, never feeding back:

```text
project I/O → behavior schema/tables → trial features → analyses → workflows
```

| Module | Owns |
| :--- | :--- |
| `schema.py` | defines and validates table contracts |
| `tdms.py` | interprets TDMS records only; emits `RAW_TRIAL_COLUMNS`, every field LabVIEW wrote and nothing inferred. Raises on a label that is neither a known code (`x`/`e`/`a`/`m`/`r`) nor an integer |
| `tables.py` | composes the project table loader with the schema |
| `classification.py` | adds trial classes, applied by the derivative stage that owns the choice (`ProjectConfig.infer_random_classes`) |
| workflows | locate inputs, call these layers, write outputs; never implement formulas |

Both inputs to class inference (`sTrialClassRaw`, `sp_design_correct`) survive
into the raw table, so a derivative is regenerable from the staged layer alone.

## Paths and filenames

BIDS-Derivatives entity ordering (`sub-ses-task-acq-run-proc-space-desc-suffix`,
see `meg_tokens/io/contract.py`), but `desc` is a hyphen-joined growing tag list
(`desc-slow_beh`) rather than a single value. Every value chained into `desc` is
recorded verbatim in the sidecar's `metadata`; the two must never disagree.
Changing this breaks every `DerivativeLayout` path builder.

Build paths with `meg_tokens.io.derivative_path`, never by hand:

```python
from meg_tokens.io import derivative_path

path = derivative_path(
    "/data/tokens-bids", subject="H01", datatype="beh",
    task="tokens", run="1", description="slow", suffix="beh", extension=".tsv",
)
# /data/tokens-bids/derivatives/sub-H01/beh/sub-H01_task-tokens_run-1_desc-slow_beh.tsv
```

`datatype` defaults to `"meg"`.

On `fir`, the unified roots are:

| Root | Holds |
| :--- | :--- |
| `/scratch/hamza97/meg-tokens/BIDS/derivatives` | all subject/group derivatives (preprocessing, epochs, source models/forwards/inverses, ERPs, region single-trial band power and means for total, induced, and band LCMV, and default state-space outputs under `state_space/`) |
| `/project/rrg-kjerbi/hamza97/meg-tokens/BIDS/derivatives` | `fsaverage` band-power means (`*_space-fsaverage_*_powermeans.h5`, total and induced, 2,560 files; provenance and launch archives under `/project/rrg-kjerbi/hamza97/meg-tokens/archive`) |
| `/nearline/rrg-kjerbi/hamza97/meg-tokens/` | cold archives (raw archives, leakage JSONs, checkpoint archives) |

## Preprocessing derivatives

Two cleaned recordings per staged run, one per cleaner, on a shared trunk.
`proc` names the cleaner (`dss`, `ica`); `desc` keeps the condition and
grows the `artifact` tag onto it. The artifact file is the residual — what that
cleaner removed — so the two estimates are the same quantity.

```
derivatives/sub-H01/meg/sub-H01_task-tokens_run-1_proc-dss_desc-fast_raw.fif
derivatives/sub-H01/meg/sub-H01_task-tokens_run-1_proc-dss_desc-fast-artifact_raw.fif
derivatives/sub-H01/meg/sub-H01_task-tokens_run-1_proc-dss_desc-fast_raw.json
```

Sidecar carries `stream`, `rank` and `n_dimensions_removed` (both cleaners
reduce rank and the inverse operator needs it), `compensation_grade_source` and
`compensation_applied`, annotated seconds before and after cleaning, the
per-cleaner detail, and the share of each magnetometer's variance the
head-movement regression removed (`head_movement_variance_removed_median`,
`head_movement_variance_removed_max`).

Every path below preprocessing names its stream (`proc`): the cleaners are
alternatives, not degrees of one thing, so there is no default.

## Epoch derivatives

One file per staged Fast and Slow run, stream and lock (`go`, `enter`,
`feedback`, `decision`); `desc` is the condition and the lock. RT runs are not
epoched: they only measure the motor baseline that decision time subtracts.

```
derivatives/sub-H01/meg/sub-H01_task-tokens_run-1_proc-dss_desc-fast-go_epo.fif
derivatives/sub-H01/meg/sub-H01_task-tokens_run-1_proc-dss_desc-fast-go_epo.json
```

Go cues come from the raw BIDS `events.tsv`, paired with the run's started
trials. The recordings carry no press or feedback trigger, so the other locks
sit at a behavioral offset from the go cue (`rawRT`, `tTrialEnd - tGO`,
`dt_ms`); a trial without a response has no `enter` or `decision` epoch. Epochs keep the MEG and reference sensors, carry the trial features
plus `tGO`, `tEnterTarget`, `tTrialEnd`, `go_onset_s` and `lock_onset_s` as
metadata, and span the lock's analysis window. An epoch whose window touches a
`BAD` annotation or runs past the recording is dropped and its reason kept in
the drop log; anything filtered is filtered on the continuous recording, not
on the epochs. An epoch the marks keep is still dropped, as `OUTLIER`, when any
magnetometer's log peak-to-peak over its analysis window exceeds that sensor's
cohort threshold for the stream and lock. The sidecar records the window, `outlier_sd`, the counts, the go cues
reconstructed, trials excluded or truncated, and the dropped epochs by reason.
A file whose rejection kept no epoch (16 of 2,048, all H10's) is still written
with its sidecar (`n_epochs` 0) as the record of why; MNE reads it back without
its metadata columns, and `epoched_meg_runs` does not return it.

The thresholds come from two derivatives built before any epoch is written.
Per subject and stream, every epoch the marks keep, one row each (`condition`,
`run`, `lock`, `trial`) with one column per magnetometer:

```
derivatives/sub-H01/meg/sub-H01_task-tokens_proc-dss_desc-epochamplitudes_meg.tsv
```

Per stream, the cohort's threshold per lock (rows) and magnetometer (columns),
the median plus `outlier_sd` robust SDs over every subject's table; the sidecar
names the subjects and the epoch counts:

```
derivatives/sub-group/meg/sub-group_task-tokens_proc-dss_desc-epochthresholds_meg.tsv
```

## Source derivatives

Per subject, the broadband noise covariance (for the inverse), five
band-matched noise covariances (for the band LCMV), the BEM solution and the
source space (the cortex and 17 deep structures, one volume); per staged Fast
and Slow run, the forward model; per run and stream, the inverse operator. No
source estimate and no LCMV filter is stored: the band-power and leakage
workflows build what they apply.

```
derivatives/sub-H01/meg/sub-H01_task-tokens_desc-noise_cov.fif
derivatives/sub-H01/meg/sub-H01_task-tokens_desc-noise-<band>_cov.fif
derivatives/sub-H01/meg/sub-H01_task-tokens_bem.fif
derivatives/sub-H01/meg/sub-H01_task-tokens_space-subject_src.fif
derivatives/sub-H01/meg/sub-H01_task-tokens_run-1_desc-fast_fwd.fif
derivatives/sub-H01/meg/sub-H01_task-tokens_run-1_proc-dss_desc-fast_inv.fif
```

The covariance sidecar names the empty room, its acquired compensation grade,
flux jumps, seconds used, estimator and `hours_from_recording`; the BEM sidecar
the conductivity, `ico` and number of layers; the source-space sidecar the
cortical spacing, the volume grid (`volume_spacing_mm`), `n_sources`,
`n_cortical_sources` and `n_deep_sources` per `aseg` structure; the inverse
sidecar the stream, `rank`, `operator_residual`, `operator_rank_gap`, `loose`
(cortex and volume) and `depth`. Every source-model, forward, inverse, power,
merged-power, means, evoked, and leakage output records runtime and git
provenance through `meg_tokens/io/provenance.py`.

Deep leakage (`meg leakage`) writes one JSON file per
run and stream into the directory it is given
(`leakage_<subject>_<condition><run>_<stream>.json`): per deep structure and per
method (`sloreta`; `lcmv` per band, `pooled` and, with `--per-run`,
`per_run`), the shares of its estimate's cross-talk from itself, the cortex,
the other structures and unassigned volume points (`own`, `cortex`,
`other_deep`, `unassigned_volume`), the shares of its sources whose
point-spread peaks inside it and in the cortex (`found`, `found_in_cortex`),
and the cortical sources whose point-spread peaks inside it (`ghosts`).
`--summary` writes the medians over a directory's files.

## Band-power derivatives

Computed per run, stream and band (every lock), then assembled per subject,
stream and lock (`go`, `decision`, `enter`, `feedback`): every kept trial of the eight
Fast and Slow runs, in run order, with one table of its trials.

```
# Per-run part (removed once assembled):
derivatives/sub-H01/meg/sub-H01_task-tokens_run-1_proc-dss_space-HCPMMP1_desc-fast-alpha_power.h5
derivatives/sub-H01/meg/sub-H01_task-tokens_proc-dss_space-HCPMMP1_desc-go_power.h5
derivatives/sub-H01/meg/sub-H01_task-tokens_proc-dss_desc-go_trials.tsv
<fsaverage_root>/derivatives/sub-H01/meg/sub-H01_task-tokens_run-1_proc-dss_space-fsaverage_desc-fast-alpha_power.h5
```

An assembled file holds `power`, trials x bands x sources x times, float32,
linear (|z|² of the sLORETA estimate at λ² = 1), at 600 Hz over the lock's
analysis window, chunked one trial and band at a time; `times` (s from the
lock), `bands` (`theta`, `alpha`, `beta`, `gamma`, `highgamma`),
`band_edges_hz`, `sources` and `n_sources`. The sources are the 360 HCP-MMP1
regions (left then right, as the annotation orders them) followed by the 17
deep structures in `VOLUME_LABELS` order; `n_sources` gives how many of the
subject's sources each averages. A sample whose filter reaches a flux jump or
the recording's end is NaN, as is a region with no source. Row `i` of `power`
is row `i` of the trials table: the epoch metadata plus `subject`,
`condition`, `run` and `epoch` (the epoch's index in its run's drop log). The
sidecar names the method, λ², orientations, bands, transition widths,
`invalid_near`, `n_trials` and `empty_sources`.

The means per condition and per decision-time quintile, one file per subject,
stream and lock (`*_space-HCPMMP1_desc-<lock>_powermeans.h5`), average the
trials three ways: `condition_power`, `condition_log10` and `condition_db`
(the twelve conditions x bands x sources x times) and the same `quantile_*`
(Fast q1-q5, Slow q1-q5 of the subject's decision times), each NaN-ignoring:
linear power, log10 of each trial's power, and 10 log10 of each trial's power
over its own baseline, its mean power from -0.2 to 0 s in its go epoch (the
trial matched across locks by `condition`, `run` and `nTrialIndex`; a trial
without a kept go epoch is left out of the dB means). `*_n` counts the trials,
`*_n_db` those with a baseline; `log10_center` (bands x sources) is the mean
log10 power over every trial and time of the lock; `quantile_dt_ms` the
quantiles' mean decision times.

The `fsaverage` power is written one file per run, stream and band under its
own BIDS-like root (`band_power.fsaverage_root`, on `fir`
`/project/rrg-kjerbi/hamza97/meg-tokens/BIDS`, derivatives under
`/project/rrg-kjerbi/hamza97/meg-tokens/BIDS/derivatives`): per lock,
`<lock>/power`, trials x 8,196 `oct6` sources (left then right) x times, and
`<lock>/times`, in the order of the lock's epoch file. On `fir`, the per-run
`fsaverage` single-trial parts are removed once the 2,560 `fsaverage`
condition/quintile means (`*_space-fsaverage_*_powermeans.h5`, total and
induced) are computed and verified.

**The induced copy.** `--induced` on `meg band-power`, `band-power-merge`,
`band-power-means` and `band-power-means-fsaverage` computes a second copy of
band power (read by `state-space` when `source_method = "induced"`), every
name's description
ending in `induced` (`..._desc-fast-alpha-induced_power.h5`,
`..._desc-go-induced_power.h5`, `..._desc-go-induced_powermeans.h5`): before
filtering, every go cue's, token jump's (before the press by side, after it by
speed), press's and feedback's response is estimated over the whole run by
MNE's `linear_regression_raw` (−0.2 to +0.8 s) and taken out of the
magnetometers. The trials and their tables are the first copy's; the first
copy is left as it is.

The fsaverage means (`band-power-means-fsaverage`) are the same three forms,
groups, counts and baseline on the 8,196 `fsaverage` sources, one file per
subject, stream, lock and band under the fsaverage root
(`*_space-fsaverage_desc-<lock>-<band>_powermeans.h5`, about 4.4 TB for the
cohort): `condition_<measure>` (12 x sources x times), `quantile_<measure>`,
`*_n`, `*_n_db`, `log10_center` (sources), `quantile_dt_ms`, `times`,
`vertices_lh`, `vertices_rh`. They equal the region means' computation on
the same trials.

**Band LCMV copy (`lcmv`).** `beamformer_power` computes a pooled band-specific
LCMV copy across the same four locks (`go`, `decision`, `enter`, `feedback`)
using band-matched `shrunk` empty-room noise covariances, `reg = 0.05`,
`max-power` orientation, and `reduce_rank=True` across all 377
regions/structures (`..._desc-<lock>-lcmv_power.h5` and
`..._desc-<lock>-lcmv_powermeans.h5`). Runs with zero kept epochs write no LCMV
part and are skipped cleanly during merge and means assembly.

## Event-related-field derivatives

Per subject, stream and lock, the twelve condition averages (Fast/Slow ×
easy/ambiguous/misleading × right/left choice), every Fast and Slow run
combined in source space, one file per run in the sensors. Each condition is
defined as an MNE metadata query string in `meg_tokens/core/constants.py`
(`TWELVE_CONDITION_QUERIES`, including `primary_analysis_eligible == True`) and
selected with `epochs[query]`:

```
derivatives/sub-H01/meg/sub-H01_task-tokens_proc-dss_space-HCPMMP1_desc-enter_erp.h5
derivatives/sub-H01/meg/sub-H01_task-tokens_proc-dss_space-fsaverage_desc-enter_erp.h5
derivatives/sub-H01/meg/sub-H01_task-tokens_run-1_proc-dss_desc-fast-enter_ave.fif
```

All are signed sLORETA estimates at `nave = 1`, NaN for a condition with no
trial. `space-HCPMMP1` holds `erp`, conditions x 360 regions x times (cortex
normal component, sign-flipped region mean), and `deep`, conditions x 17
structures x 3 x times (the mean of each of head x, y, z over the structure's
sources, `deep_axes`), with `sources`, `deep_sources`, `n_trials`,
`conditions` (named `<speed>-<class>-<side>`, e.g. `fast-easy-right`) and
`times`. `space-fsaverage` holds `erp`, conditions x 8,196 `oct6` sources x
times (cortex normal component), with `vertices_lh`, `vertices_rh`. The
`-ave.fif` files hold the sensor averages, one file per run (each run has
its own head position), one MNE evoked per condition with trials in that run,
its `comment` the condition name and `nave` its trial count.

## Check derivatives

What the cleaning does, for the report's MEG figures
(`docs/meg.md`, Checks). Per subject, then the cohort's under `sub-group`:

```
derivatives/sub-H01/meg/sub-H01_task-tokens_desc-cleaning_checks.h5
derivatives/sub-group/meg/sub-group_task-tokens_desc-cleaning_checks.h5
derivatives/sub-group/fig/sub-group_task-tokens_desc-checks-<view>_meg.{pdf,png}
```

`cleaning` holds a group per run (`Fast1`, `RT2`, ...) with the magnetometers'
line spectra (`line_{raw,zapline,notch}`, `line_freqs`), clean spectra
(`spectrum_{raw,trunk,dss,ica}`, `freqs`), the rim sensors' positions (`rim`)
and the artifact-locked root mean squares (`locked/<kind>/<version>`,
`locked_times`), with event counts, kept counts, and `mne-denoise` line-noise
QA metrics as attributes. The group `cleaning` file holds one entry per
subject, its runs averaged. The sidecar holds the numbers the report quotes
(including `tonic_muscle_subjects`, derived from the stored rim and median
spectra).

## State-space derivatives

Configured by one TOML file (`config/state_space.toml.template`; default
`output_root = /scratch/hamza97/meg-tokens/BIDS/derivatives/state_space`).
Paths are built by `StateSpaceLayout` (`meg_tokens/io/layout.py`). Robustness
check cells (`ica_sloreta`, `dss_lcmv`, `ica_lcmv`, `dss_induced`,
`dss_sloreta_log10`) store their Steps 1–3 outputs under
`<output_root>/robustness/<cell>/` with the same layout and their own
`config.toml` (resolved by `StateSpaceAnalysisLayout.steps_layout`). When
`subjects` is omitted from the TOML file, Steps 1–3 discover participants with
staged MEG via `meg_bids.staged_subjects`, which delegates to
`mne_bids.get_entity_vals(bids_root, "subject", ignore_subjects="emptyroom",`
`ignore_datatypes=("beh", "anat"))` (returning all 32 staged participants
`H01`–`H32` on `fir`). This filtering works indirectly at `get_entity_vals`'s
default `maxdepth=1`: MEG participants have `sub-XX_scans.tsv` one level down
(written by `write_raw_bids`), which matches and stops the walk inside that
participant directory, whereas behavior-only (`sub-XX/beh/`) and anatomy-only
(`sub-XX/anat/`) folders have no scans file and their datatype directories are
excluded by `ignore_datatypes`. Steps 1–3 stop with a missing-file error if a
discovered participant lacks band power. Each step copies the TOML file to
`config.toml` and writes `<step>_provenance.json` (`trial_tables`, `pca`,
`geometry`) recording git and package provenance (including `coco-pipe`, pinned
in `pyproject.toml`, and `mne-bids>=0.21`, required by `coco-pipe`) through
`meg_tokens/io/provenance.py` (`coco_pipe.utils.get_environment_info`),
timings, resolved settings, and run-health counts.

Fit, 12-class, and error groups are defined as MNE-style query strings in
`meg_tokens/core/constants.py` (`FIT_GROUP_QUERIES` for the 4 speed ×
choice-side fit groups, `TWELVE_CONDITION_QUERIES`, and
`ERROR_CHOSEN_SIDE_QUERIES`), each including
`primary_analysis_eligible == True` and using the trial-table condition spelling
(`Fast`/`Slow`). Steps 2–3 select groups with `trials.query` or
`DataContainer.select`; decision-time quintiles are built by
`build_quintile_groups` using `pd.qcut`.

```text
<output_root>/config.toml
<output_root>/<step>_provenance.json
<output_root>/trial_tables/sub-H01_lock-enter_trials.tsv
<output_root>/trial_tables/sub-H01_lock-enter_latents.h5
<output_root>/trial_tables/summary.tsv
<output_root>/pca/band-beta_pca.h5
<output_root>/pca/band-beta_replication.h5
<output_root>/pca/single_trials/sub-H01_lock-enter_scores.h5
<output_root>/pca/summary.tsv
<output_root>/pca/run_baselines.h5
<output_root>/geometry/band-beta_geometry.h5
<output_root>/geometry/summary.tsv
<output_root>/robustness/<cell>/config.toml
<output_root>/robustness/<cell>/{trial_tables,pca,geometry}/...
```

- **Step 1 (`state-space trial-tables`).** Joins each participant's per-lock
  MEG trial table to Stage 2 behavioral trial features and sequential-sampling
  model predictions (`ssmtrialpredictions`). Decision-time token-lead and
  evidence-side columns are named `token_lead_at_decision_correct`,
  `token_lead_at_decision_chosen`, and `evidence_side_at_decision`. On join,
  Stage 2b's `decision_variable_at_decision` (the model's filtered evidence) is
  renamed to `{model}_filtered_evidence_at_decision` (while Stage 2b behavioral
  files remain unchanged), so `decision_variable` consistently means filtered
  evidence multiplied by urgency across Steps 1–3. `*_latents.h5` stores
  post-commitment-masked model time courses on the model clock (`times_s`,
  `model_time_at_lock_zero_s`, `{model}_filtered_evidence_{correct,chosen}`,
  `{model}_urgency`, `{model}_decision_variable_{correct,chosen}`,
  `{model}_commit_index`, and `success_probability_{correct,chosen}`).
- **Step 2 (`state-space pca`).** Under `db_run` (default),
  `_subject_run_baselines` runs once per participant before fitting, aggregating
  linear pre-go (−0.5 to −0.2 s) baseline power by `(condition, run)`
  (`condition` values `Fast`/`Slow`) via `DataContainer.aggregate` and writing
  `run_baselines.h5` (linear baselines and trial counts; provenance records
  `n_runs_total` and `n_runs_below_min_trials`). `log10`
  provides a sensitivity variant centred per region without run baselines. Each
  band of HCP-MMP1 cortical single-trial power (excluding the 17 deep structures
  and any region without finite values) is read in one HDF5 slice into a
  `coco-pipe` `DataContainer` that cleans non-finite values once on load and
  checks the trial count against Step 1's trial table. Split means are
  aggregated directly in xarray (`float64`), and one grand-average PCA per band
  (`n_components = 20`, `covariance_eigh` solver) fits the 4 groups in
  `FIT_GROUP_QUERIES` over `fit_window_s` (−1.25 to +1.2 s). `band-<band>_pca.h5`
  holds `components` (20 × regions), `mean`, `explained_variance_ratio`,
  `explained_variance`, `participation_ratio`, `fit_counts`, `subjects`,
  `fit_groups`, `sources`, `dropped_sources`, `fit_times`, and
  `projections/<lock>/` (`fit_scores`, `class12_scores`, `err_ch_scores`,
  `quintile_scores` on `go` and `enter`, stored in `float64`,
  plus group counts and per-component `projected_variance_ratio`).
  `band-<band>_replication.h5` (root attribute `band` only; stability settings
  are recorded in `pca_provenance.json`) holds reference-matched split-half
  stability outputs (`split_half`, `split_half_n >= 1`, default 200; refits keep
  20 components) evaluated on the leading `top_k` (default 4) components via
  `coco-pipe` `match_components`, so column `i` refers to full-fit component
  `i` in every split. `pca/summary.tsv` marks a component as replicated
  (`split_half_pass`, copied to `named`) when the median absolute cosine over
  splits is at least `split_half_median_min` (0.80) and the 5th percentile is at
  least `split_half_q05_min` (0.60).
  `single_trials/*_scores.h5` stores centred 20-component
  single-trial scores in `float32` (`bands × trials × times × 20`).
- **Step 3 (`state-space geometry`).** Computes per-participant trajectory
  geometry in `top<k>` (`top_k`, default 4 → `top4`) and single-component
  (`pc1`–`pc<k>`) spaces via `coco-pipe`. Condition means use every eligible
  trial at each sample where it has data and are read directly from Step 2's
  `projections/<lock>/fit_scores` (cropped to `fit_window_s` and sliced to
  `top_k` components); single-trial measures use trials complete over the fit
  window and read Step 2's `single_trials/*_scores.h5` filtered by
  `FIT_GROUP_QUERIES` across all 6 fixed pairs in `GEOMETRY_PAIR_SPECS`.
  `band-<band>_geometry.h5` writes Step 2's `fit_counts` as `condition_counts`
  (matching the condition means) and records single-trial NaN exclusions in its
  own dataset `condition_dropped_nan_counts`, with the per-band dropped-trial
  total in `geometry_provenance.json`. Gaussian smoothing uses
  `smooth_sigmas_ms = (25.0, 10.0, 50.0)`, with the first entry (25 ms) as the
  primary sigma used for curvature (`mean_curvature`), turning angle
  (`mean_turning_angle`), and tortuosity (`tortuosity`). Trajectories are
  cropped to `turn_window_s` (−1.0 to +0.13 s) and `turn_wide_window_s`
  (−1.0 to +0.30 s) before smoothing so post-window feedback activity does not
  enter the hinge turn-time fit. Pairwise metrics use matched-trial-count
  (equal-N) draws (`equalize_draws = 50`) plus cross-validated split-half
  separation and speed (`cv_separation_sq`, `cv_speed_sq_a`, `cv_speed_sq_b`).
  `geometry/summary.tsv` records NaN counts under `nan_speed`, `nan_turn`, and
  `nan_centroid_sep` (aggregated in `geometry_provenance.json` as
  `total_nan_speed`, `total_nan_turn`, and `total_nan_centroid_sep`).

## Stage 0: Raw BIDSification

Raw CTF media carries no condition/run label (`H02_DDM-tthiery_20180213_03.ds`
is a subject prefix, date and sequential index). Two entry points, and no
separate command per data type:

| Command | Does |
| :--- | :--- |
| `meg-tokens meg stage-raw` | matches each session to a behavioral run, writes the manifest |
| `meg-tokens meg apply-raw-staging` | copies what the manifest says, fresh or hand-edited |

```text
BIDS/sub-H02/meg/sub-H02_task-tokens_acq-slow_run-1_meg.ds
BIDS/sub-H02/beh/sub-H02_task-tokens_acq-slow_run-1_beh.tsv
BIDS/sub-H02/anat/sub-H02_T1w.nii.gz
BIDS/sub-emptyroom/ses-20180213/meg/sub-emptyroom_ses-20180213_task-noise_meg.ds
```

Entities: condition uses `acq` (`Slow2` -> `acq-slow_run-2`) because `desc` is
derivatives-only in BIDS; `task` stays singular (`tokens`); no `ses` entity,
one acquisition date per subject.

### Matching

Candidates are pre-filtered by duration class (315s Slow/Fast, 135s RT,
everything else excluded), then matched on inter-trial-interval fingerprint.
A fingerprint match is accepted only when **all three** hold:

- mean absolute error within `fingerprint_max_error_ms` (5ms)
- beats the runner-up by at least `fingerprint_min_separation` (20x)
- no other run claims the same session

Unmatched runs are flagged `ambiguous` for hand-resolution. Every accepted pair
is cross-checked against the trigger-pulse count.

### Known dataset gaps

Permanent, not resolvable by re-running Stage 0:

| Subject | Kind | Gap |
| :--- | :--- | :--- |
| H05 | run RT1 | no raw MEG counterpart |
| H05 | noise | none on its recording day; the source stage takes the nearest, a day later (`nearest_emptyroom`) |
| H07, H10 | anat | no FreeSurfer reconstruction |
| H26/H27 | noise (`20181206`) | `_01.ds` `.hc` corrupt (`RuntimeError: HPI information not available`); `_02.ds` valid |
| H11 | runs Fast3/4, Slow3/4 | acquired at gradient compensation grade 0; the other 315 task runs are grade 3 |

`KNOWN_NOISE_OVERRIDES` (`meg_tokens/meg/raw_staging.py`) redirects H26/H27's
noise date to `_02.ds`.

H11's grade cannot be corrected when staging: CTF keeps it in the `.res4`
header and applies compensation on read, so an in-memory correction is not
carried into a copied `.ds`. `read_staged_raw` raises those four runs to grade
3; the sidecar records `compensation_grade_source` and `compensation_applied`.

### Manifest

`derivatives/sub-group/meg/sub-group_task-tokens_desc-rawstaging_manifest.tsv`,
via `DerivativeLayout.raw_staging_manifest()`. Every file that will be staged,
of every kind, plus every gap -- one review pass covers the whole raw layer.
Columns are `MatchResult`'s fields in declared order; the dataclass is the
single definition and the workflow derives the header from it.

| Column | Values / rule |
| :--- | :--- |
| `subject` | |
| `kind` | `run` \| `noise` \| `headshape` \| `anat` |
| `condition`, `run`, `date` | blank where the kind has none (`anat` carries no `date`) |
| `source_path` | edit this to resolve a `review` row |
| `match_method` | `fingerprint` \| `ambiguous` \| `found` \| `not_found` |
| `meg_start_pulse_count`, `behavior_trial_count` | |
| `count_agreement` | `exact` \| `within_tolerance` \| `mismatch` \| `not_applicable` \| `not_checked`; `not_checked` for `ambiguous` rows, which have no candidate to count on |
| `action` | `stage` \| `review`; only `stage` rows are materialized |
| `note` | for `review` rows, every real candidate with its Start-pulse count |
| `fingerprint_error_ms`, `fingerprint_separation` | recorded for every scored row; blank where no score exists, `separation` is `inf` when a duration class held one candidate |

To resolve a `review` row: set `source_path` and `action = stage`, save, re-run
`apply-raw-staging`. It applies the manifest exactly as saved and never
recomputes the plan.

### What each layer stages

| Layer | Rule |
| :--- | :--- |
| MEG | each matched `.ds` via `mne_bids.write_raw_bids`, which also writes `channels.tsv`, `*_meg.json`, `coordsystem.json`, `dataset_description.json`, `participants.tsv`. `*_events.tsv` comes from the trigger channel (`mne.find_events`); CTF's `MarkerFile.mrk` annotations are dropped first (`raw.set_annotations(None)`) to avoid double-counting |
| Empty room | under `sub-emptyroom/ses-<date>/meg/`, cross-referenced via `AssociatedEmptyRoom`; `workflows/sources.py` takes the one nearest each subject's first run by `scans.tsv` acquisition time, which is that link wherever one exists |
| Behavior | `parse_tdms_file(path)` under raw-legal entities; never infers trial classes. Independent of and additive to `derivatives/sub-*/beh/*_beh.tsv`. Staged for every requested subject regardless of MEG match status |
| Head shape | verbatim copy of the native CTF Polhemus export to `BIDS/sub-*/meg/sub-*_headshape.eeg`; BIDS leaves this extension to the digitizer's format |
| Anat | `subjects_dir/<ID>/mri/rawavg.mgz` -> `BIDS/sub-<ID>/anat/sub-<ID>_T1w.nii.gz` via `mne_bids.write_anat`. Lossless: identical shape, bit-identical voxels and affine, `sform_code = 2`. Row is `found`/`not_found`, needs no matching. `subjects_dir` itself is untouched |

Originals on the media and in `tdms/` are never modified. Re-copying passes
`overwrite=True`: per-run digitization varies by sub-mm noise, which is
harmless because coregistration uses a separately-managed `-trans.fif`, never
`coordsystem.json`.

## Stage 1: Behavioral Log Parsing

Input: `BIDS/sub-*/beh/`, not `tdms/`. Requires Stage 0 first; a subject
with no staged behavior raises `FileNotFoundError` naming
`apply-raw-staging`.

Filename contract: `H<subject><Condition><run>_<YYMMDD>.tdms`, `<Condition>`
in `{Slow, Fast, RT}`. Name/duplicate-run guards run in **Stage 0**
(`workflows/raw_staging._matching_tdms_files`), not here.

Output, one table per run:

```text
derivatives/sub-H01/beh/sub-H01_task-tokens_run-1_desc-slow_beh.tsv
```

Columns: `subject`, `condition`, `run`, `source_file`, `nTrialIndex`,
`sTrialClass`, `sTrialClassRaw`, `trial_class_source`, `trial_class_rule`,
`sp_design_correct`, `nInitialTime`, `nChoiceMade`, `nCorrectChoice`, `tGO`,
`tExitCenter`, `tEnterTarget`, `tTrialEnd`, `sTokenDirs`, `nTokenDir`,
`tTime`, `token_log_rows`, `token_log_short`, `nOutcome`, `rawRT`,
`isCorrect`.

| Column(s) | Rule |
| :--- | :--- |
| `sTrialClass`, `trial_class_source`, `trial_class_rule` | added here (`behavior/classification.py`); rest transcribed |
| `sTrialClassRaw` | unmodified LabVIEW label |
| `sTrialClass` | recorded label; inferred from `sp_design_correct` only for raw `'x'` |
| `infer_random_classes=false` | `'x'` left unclassified, `trial_class_rule="inference_disabled"` (`docs/behavior.md`, Findings) |
| `sp_design_correct` | absent when LabVIEW records no correct target |
| `sTokenDirs` vs `nTokenDir` | designed sequence vs runtime-recorded |
| `sp_design_correct`, `nTokenDir`, `tTime` | deserialized to numeric sequences on load; empty token logs -> empty sequences |
| `token_log_rows`, `token_log_short` | number of rows in the runtime token log; `token_log_short` marks a log that ends before the 15th token |
| `tExitCenter` | center-exit timestamp (`tEnterCenter` is not parsed since LabVIEW logged the same event as `tExitCenter`); `tEnterTarget - tExitCenter` is the only recorded movement duration, ~0 on most trials (`docs/meg.md`, Alignment QC) |
| `nOutcome == 7003` | never-started; requires `tGO==0`, `nChoiceMade==0` |

Validation: sequential `nTrialIndex`; `tGO <= tExitCenter <= tEnterTarget <=
tTrialEnd` on chosen trials; equal-length `nTokenDir`/`tTime` (matching
`token_log_rows`). Subject IDs normalized to `H01` style.

## Stage 2: Behavioral Metrics Extraction

Input: Stage 1's `derivatives/sub-*/beh/*_beh.tsv`. Eligibility is expressed as
boolean flags on every row, never by deleting it. Subject exclusions
(`ProjectConfig.subject_exclusions`) are applied before any table is built, so
an excluded subject never enters the motor baseline either.

```text
derivatives/sub-group/beh/sub-group_task-tokens_desc-trialfeatures_beh.tsv
derivatives/sub-group/beh/sub-group_task-tokens_desc-summary_beh.tsv
derivatives/sub-group/beh/sub-group_task-tokens_desc-groupstats_beh.tsv
```

### Trial features

`build_trial_features`: one row per staged trial across every subject,
including never-started and no-response trials. MEG join key is `subject`,
`condition`, `run`, one-based `run_trial_index`.

| Column | Rule |
| :--- | :--- |
| `motor_baseline_ms` | the simple RT subtracted on that trial: the subject's mean `rawRT` on RT-run trials answered with the same hand (each run's mean, then the mean over runs), or the pooled both-hands value when that hand has no usable RT response |
| `dt_ms` | `rawRT - motor_baseline_ms`, only for started, chosen Fast/Slow trials; `NaN` on RT-condition, never-started and no-response rows |
| `dt_anticipation` | flags negative `dt_ms`, which is retained rather than clipped |
| `decision_token_index` | token jumps whose logged time `tTime` is at or before the decision time `tEnterTarget - motor_baseline_ms`; 0 when the decision precedes the first jump; chosen Fast/Slow trials only, otherwise `NA` |
| `spd` | probability that the chosen target ends with at least 8 of the 15 tokens, given the first `decision_token_index` tokens of the designed sequence `sTokenDirs` (Cisek et al. 2009, Eq. 5); 0.5 before the first jump; chosen Fast/Slow trials only, otherwise `NaN` |
| `spd_log_odds` | natural log odds of `spd`, clipped to ±log 255 |
| `evidence_at_decision` | `spd - 0.5` |
| `spd_available` | `spd` is finite |
| `sp_design_early`, `sum_log_lr_design_early` | *designed* evidence from `sTokenDirs` and `nCorrectChoice`, always evaluated after the third jump regardless of when the subject responded |
| `sum_log_lr_at_decision`, `sum_log_lr_saturated`, `token_lead_at_decision` | correct-target evidence from the designed tokens seen by the decision (`decision_token_index` of them): exact log posterior odds, whether they were clipped, and the token lead |

A correct-target value outside `{1, 2}`, or a design shorter than three
tokens, yields `NaN`/`pd.NA` rather than a guess.

| Eligibility flag | True when |
| :--- | :--- |
| `is_started` | outcome is not `OUTCOME_NEVER_STARTED` |
| `has_choice` | finite `rawRT` |
| `is_no_response` | started but no choice |
| `primary_analysis_eligible` | started, chosen, Fast/Slow condition -- excludes RT runs and never-started/no-response rows |
| `design_time_alignment_valid` | chosen Fast/Slow trial whose token log covers every token before the press, so the designed sequence and the token seen at the decision align |

Lapses (started, chosen, not primary-eligible for another reason) are selected
explicitly, never by a flag's absence.

### Subject summary

`summarize_behavior`: one row per subject -- motor baseline; Fast/Slow/RT and
trial-class trial and decision-time counts; percent-correct (0--100) overall
and by condition; the count and mean of finite `spd` over primary trials,
overall (`n_spd`, `mean_spd`) and by trial class (`n_<class>_spd`,
`mean_<class>_spd` for `easy`, `ambiguous`, `misleading`; unclassified trials
are excluded from class breakdowns but counted in the overall figures).

Counts follow the eligibility rule named by the column, and two similarly named
counts are deliberately different denominators: `n_fast_trials` counts every
started Fast row including no-response trials; `n_fast_dt_trials` counts only
finite decision times among primary-eligible trials.

### Group statistics

`behavior_group_statistics`: one row per fixed, declared-in-advance contrast --
Fast-vs-Slow decision time, Fast-vs-Slow raw error count, the three pairwise
trial-class decision-time contrasts, and the three trial-class contrasts on
mean SPD (`analysis = spd`, columns `mean_<class>_spd`). The `view` column is
`primary` on every row and is kept only for the table schema. Each row
carries a paired t-test and Cohen's dz from
`behavior/math/inference.paired_subject_statistics`, excluding a subject from a
contrast when either value is non-finite. No multiplicity correction; error
counts are raw trial counts, not rates.

## Stage 2b: Behavioral Characterization Analyses

Input: Stage 2's trial-feature and subject-summary tables. The analyses are
listed in `docs/behavior.md` ("Analyses"), implemented under
`behavior/analyses/` and orchestrated by
`workflows/behavior_characterization.py`.

Each analysis writes its own derivative and, where it has one, a matching
`*stats` group-statistics derivative, so one failed model never truncates the
rest of the output:

```text
derivatives/sub-group/beh/sub-group_task-tokens_desc-conditionclass_beh.tsv
derivatives/sub-group/beh/sub-group_task-tokens_desc-conditionclassstats_beh.tsv
```

`spdcumulative` has one row per trial class and SPD threshold, over every
primary trial with a finite `spd`; it has no `view` column.

Every sidecar records the analysis name, the subjects included and excluded,
and both source table paths.

One analysis joins an optional input:

| Analysis | Optional input | When absent |
| :--- | :--- | :--- |
| `individual_profile` (source of `individualprofile`, `individualcorrelations`) | `--neural-metrics`, a TSV/CSV with a `subject` column | those columns are absent, not backfilled |

### Sequential-sampling derivatives

Fitting is a separate step -- `behavior ssm-fit --subjects <ids> --n-jobs <n>`
-- writing per-subject tables at the subject-level path. With
`--conditions all fast slow` (any subset), each condition is written to its
own table, named with the condition appended (`ssmcomparisonall`,
`ssmcomparisonfast`, `ssmcomparisonslow`, and the same for `ssmtimecourse`
and `ssmtrialpredictions`), so one array task per subject and condition never
shares a path. `behavior ssm-aggregate` pools a subject's whole-subject table,
or its three condition tables when there is none, checks that every
condition × model row is present and that the parts carry matching git
provenance, and is the only writer of the `ssm*` group tables. `behavior
characterization` neither reads nor writes any `ssm*` table. `behavior subjects` prints the subject list the
steps agree on. Every model needs the optional `pyddm` dependency
(`pip install meg-tokens[modeling]`). The code is the package
`meg_tokens/behavior/analyses/sequential_sampling/` (`models`, `fitting`,
`evaluation`, `recovery`).

```text
derivatives/sub-H01/beh/sub-H01_task-tokens_desc-ssmcomparison_beh.tsv
derivatives/sub-H01/beh/sub-H01_task-tokens_desc-ssmcomparisonfast_beh.tsv
```

| Derivative | One row per | Holds |
| :--- | :--- | :--- |
| `ssmcomparison` | subject, condition, model | log-likelihood, AIC, BIC, criterion difference against the integrator fit, trial count, `n_token_sequences`, and `t_dur_s` -- the integration horizon (8 s for every fit), so a fit is reconstructible from its row via `build_model(model, {parameter: value, ...}, settings=FitSettings(t_dur_s=t_dur_s))` |
| `ssmcomparisonstats` | analysis | `ssm_mechanistic_model_comparison` (each candidate against `ddm`, by AIC and BIC) and `ssm_urgency_condition_contrast`, distinguished by the `analysis` column |
| `ssmtimecourse` | subject, condition, model, trial class, time point (20 ms grid) | `criterion`, `mean_decision_variable`, `predicted_density_correct`/`_error`, `observed_density_correct`/`_error` |
| `ssmtrialpredictions` | trial, model, keyed by `trial_id` | `criterion_at_decision`, `decision_variable_at_decision` (the model's filtered evidence, compared against `1 / urgency`, and renamed to `{model}_filtered_evidence_at_decision` when joined in state-space Step 1), `predicted_accuracy` |
| `ssmdistributionchecks`, `ssmdistributioncheckstats` | subject, condition, model, trial class, outcome, quantile / condition, model, trial class, outcome, quantile | observed and fitted decision-time quantiles (10th, 50th, 90th) from the full-resolution first-passage densities, and their subject-level residual statistics |
| `ssmrobustness<configuration>` | subject, configuration, condition, model | one subject's refit under one robustness configuration (`ssmrobustnesssolver20ms`, `ssmrobustnessexpandedbounds`, `ssmrobustnessnondecisionbelowzero`), written by `behavior ssm-robustness --subjects <id> --configuration <name>` |
| `ssmrobustness`, `ssmrobustnessstats` | configuration, condition, model (per subject) / analysis | the merged refits and their group statistics, written by `behavior ssm-robustness-aggregate` |

`ssmtimecourse`, `ssmtrialpredictions` and `ssmdistributionchecks` are
written by `ssm-fit` from the same fitted models, because refitting to draw a
curve costs half an hour; `ssm-aggregate` pools them and writes
`ssmdistributioncheckstats`. `ssm-evaluate` (held-out folds) and
`ssm-recovery` take `--n-jobs`; the number of workers changes the wall time
only, and the results are the same.

| Model | Parameters |
| :--- | :--- |
| `ddm`, summed evidence, fixed threshold | `drift_scale`, `bound`, `nondecision_s` |
| `collapsing`, summed evidence, threshold `bound / (1 + collapse_rate · t)` | `drift_scale`, `bound`, `collapse_rate`, `nondecision_s` |
| `filtered_fixed`, 200 ms low-pass filtered evidence, fixed threshold | `drift_scale`, `bound`, `nondecision_s` |
| `urgency`, 200 ms filtered evidence, threshold `urgency_scale / (t + urgency_onset_s)` | `drift_scale`, `urgency_scale`, `urgency_onset_s`, `nondecision_s` |
| `urgency_free_tau`, `urgency` with the filter time constant fitted (0.02-10 s), leak form | `leak_gain`, `filter_tau_s`, `urgency_scale`, `urgency_onset_s`, `nondecision_s` |
| `additive_urgency`, 200 ms filtered evidence, threshold `max(bound − additive_scale · t, 0.01)` | `drift_scale`, `additive_scale`, `bound`, `nondecision_s` |
| `ddm_variability`, starting point uniform within ± `start_fraction` of the initial threshold, delay uniform on [`nondecision_s`, `nondecision_s + nondecision_spread_s`] | `ddm`'s, plus `start_fraction` (0-0.9), `nondecision_spread_s` (0-0.3 s) |
| `urgency_variability` | `urgency`'s, plus `start_fraction`, `nondecision_spread_s` |

Every parameter column is present in the table and missing where a model does
not use it. Robustness configurations: `solver_20ms` (20 ms solver step),
`expanded_bounds` (upper limits of `urgency_scale`, `urgency_onset_s`,
`collapse_rate`, `bound`, `drift_scale`, and `leak_gain` doubled), and
`nondecision_below_zero` (`nondecision_s` may go down to -0.3 s).


A subject-condition cell with fewer than 50 scorable trials is written with
`converged=false` and missing estimates. A fitted cell is `converged` when its
best start has a finite objective and differential evolution (at most 2,000
generations) did not stop at its iteration limit; `start_objectives`,
`start_converged` and `start_messages` record every start. A parameter within
1% of its range from a limit is listed in `nested_limit_parameters` when the
model reduces there to a simpler one in the set (`collapse_rate`,
`additive_scale`, `start_fraction` or `nondecision_spread_s` at 0,
`filter_tau_s` at its upper limit) and in `boundary_parameters` otherwise;
`boundary_hit` flags the latter. Neither kind gets a standard error. Anticipations (non-positive `dt_ms`)
are dropped rather than flagged -- the one place in the pipeline a trial is
deleted.
