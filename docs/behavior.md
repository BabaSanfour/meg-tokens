# Behavior

| Stage | Command | Purpose | Input → Output |
| :--- | :--- | :--- | :--- |
| 0: Raw BIDSification | `meg stage-raw`, `meg apply-raw-staging` | Match raw CTF/TDMS media to behavioral runs by inter-trial-interval fingerprint and copy it into a BIDS layout | Raw CTF `.ds` + `.tdms` → `BIDS/sub-*/{meg,anat}` and a minimally-parsed `BIDS/sub-*/beh/*_beh.tsv` |
| 1: Behavioral Log Parsing | `behavior ingest` | Turn the raw per-run TDMS transcription into an analysis-ready table, inferring trial class for random (`x`) trials | `BIDS/sub-*/beh/*_beh.tsv` → one derivative table per run |
| 2: Behavioral Metrics Extraction | `behavior analyze` | Derive the canonical trial-feature and subject-summary tables every downstream analysis reads | Stage 1 tables → trial-feature, summary, and group-stats tables |
| 2b: Behavioral Characterization | `behavior characterization`, `behavior ssm-fit` | Run the fixed analysis battery: distributions, design effects, evidence/criterion, sequential-sampling model fits, individual differences, cross-species comparison | Stage 2 tables → the analysis battery |

Full schema and validation for every stage:
`docs/data_contract.md`. Model specification for Stage 2b's sequential-sampling
fit: the docstrings of the package
`meg_tokens/behavior/analyses/sequential_sampling/` (`__init__.py` and
`models.py`).

## Analyses

Group inference is two-stage throughout: one fit per subject, then a test
across subjects on the fitted values — the random-effects equivalent of a
mixed model with by-subject random slopes, without a modelling dependency.
The sequential-sampling fits are the exception: maximum-likelihood point
fits, pooled under a population model rather than a paired test.

Each analysis writes its own derivative
(`sub-group_task-tokens_desc-<name>_beh.tsv`) and, where it has one, a
matching `<name>stats` group-statistics derivative, so one failed model
never truncates the rest of the output.

### `behavior/analyses/distributions.py`

- `spdcumulative` — SPD cumulative distributions by trial class, over every
  primary trial with an SPD, reported pooled and as the mean of per-subject
  curves.
- `dtdistribution` — subject-level DT quantiles, skewness, and kurtosis per
  condition, class, and condition × class cell; class and Fast/Slow
  contrasts on each statistic.
- `dtgeometry`, `dtgeometrystats` — for each decision-time contrast (Fast vs.
  Slow and the three difficulty pairs), whether the two distributions differ
  by a fixed delay, a proportional stretch, or a change of shape: quantile
  differences and log ratios, SD/CV against what each model predicts, a
  per-subject stretch factor, and the KS ladder before and after removing a
  median offset and a median factor.

### `behavior/analyses/design_effects.py`

- `conditionclass` — DT and accuracy for all six condition × class cells,
  with a fully within-subject 2 × 3 ANOVA (main effects and interaction,
  each against its own `effect × subject` error term).
- `conditionclasscontrasts` — the planned contrasts that ANOVA cannot state:
  per-class Fast→Slow stretch factors (geometric mean, bounded on log
  ratios), their additive counterparts, the easy-vs-misleading bound on the
  leftover additive interaction, and each class's accuracy against chance.
- `choiceside` — left/right choice proportions, DT asymmetry, and accuracy
  asymmetry, overall and per condition.
- `timeontask`, `conditionorder` — block-order effects from the session
  clock (`nInitialTime`), the only field that recovers it, since Fast and
  Slow blocks interleave and `nTrialIndex` restarts at 1 in each run.
- `withinblockdecile` — the same within-block position resolved into deciles
  cut *within each block*, observed and trial-class-adjusted, per condition;
  `withinblockdecilestats` tests the shape the single linear coefficient in
  `timeontask` cannot describe.
- `lapses`, `extremedt`, `extremedttrials` — no-response outcomes
  summarized by LabVIEW code; extreme DTs flagged at a robust
  median-absolute-deviation cutoff and listed by trial, never removed.

### `behavior/analyses/evidence.py`

- `criterionscale`, `criterionscaleprofile`, `criterionscalestats` — the
  evidence criterion against decision time on both available scorings
  (first-order SumLogLR and the exact posterior in log odds), fitted on the
  one trial set where both are defined. Reports each scale's slope, the
  bounded Fast/Slow contrast, a test of departure from linearity, and the
  paired between-scale contrast that is the figure's result.

Two evidence scales are kept distinct. `sum_log_lr_at_decision` is the exact
posterior log odds from Equation 1; certainty is reported at ±log 255 rather
than propagated as infinity. The criterion analysis instead follows Cisek et
al. (2009): first-order chosen-target `SumLogLR`, a fixed log-likelihood
increment per token and therefore proportional to the selected-minus-
unselected token count. It is derived from `token_lead_at_decision` and
`isCorrect` in `behavior/analyses/evidence.py`; it is not silently equated
with the horizon-dependent exact posterior.

- `criteriondecline` — first-order chosen-target SumLogLR at commitment
  against continuous decision time, on trials whose token log aligns with the
  design (14 or 15 rows, `design_time_alignment_valid`), excluding
  pre-first-token anticipations.
- `reversecorrelation` — per-subject logistic weights for each of the
  first eight jumps, tokens after commitment coded as unseen, plus a
  model-free kernel and a Fast/Slow comparison per jump.
- `conditionalaccuracy`, `conditionalaccuracystats` — accuracy across
  within-subject DT quantiles per condition, resolved by trial class and
  reported observed and class-adjusted. Bins are cut on all of a subject's
  trials, so the class rows partition the pooled row and every class is read
  at the same decision times. Registers each stratum's accuracy against
  chance, its slope in two units (per quintile and per second), the
  class-adjusted slope, each class's share of each bin, and the bounded
  Fast/Slow contrast on every slope.
- `continuousevidence`, `continuousevidenceprofile`, `continuousevidenceorder`,
  `continuousevidencestats`
  — early evidence (the design's success probability after 3 of 15 tokens) and
  what it predicts, over every task trial including unclassified random ones.
  The per-subject fits regress DT on evidence strength and accuracy on signed
  evidence, and each carries `n_predictor_levels`, because three tokens admit
  only four splits: those coefficients are contrasts between two and four
  levels, not tested linear trends. The profile resolves every level by trial
  class, and the statistics register the contrast between classes at a level,
  the contrast between levels within a class, and the bounded Fast/Slow
  contrast on each coefficient. The order profile resolves the same window by
  the *sequence* of the first three tokens, because a lead is reachable several
  ways and classes at one level can hold disjoint orders; its statistics give
  each class's share of each order and the effect of the first jump with class
  and level held fixed.
- `urgency` — per-subject intercept and slope of evidence at decision
  against decision time, by condition, on both evidence scales (`spd` and
  `spd_log_odds`).

### `behavior/analyses/sequential.py`

- `posterror` — the local pair `DT(error+1) − DT(error−1)`, decomposed
  against each subject's own mean into post-error slowing and pre-error
  speeding, with the classical post-error−post-correct contrast beside it.
  Adjacency is broken by any gap in `run_trial_index`.
- `choicehistory` — win-stay/lose-shift and lag-1 side autocorrelation.

### `behavior/analyses/sequential_sampling/`

- `ssmcomparison` — sequential-sampling model fits, one row per subject,
  condition, and model. `behavior ssm-fit` fits fourteen models to the same
  trials under one observation model: the Thura et al. (2012) urgency-gating
  reproduction, doi:10.1152/jn.01071.2011, a fixed-threshold integrator, a
  collapsing-threshold integrator, filtered evidence against a fixed
  threshold, urgency gating with a fitted filter time constant, filtered
  evidence with additive urgency, and the integrator and urgency models
  with trial-to-trial variability, and six of these driven by the log odds of
  winning instead of the token lead. The compute-node-only aggregation and
  evaluation stages follow (order: `README.md`, "Stage ordering for the
  sequential-sampling models"). Every candidate is reported with
  log-likelihood, AIC, BIC, and the criterion difference against the
  integrator fit; the group table counts the subjects each model wins, tests
  that difference across subjects, and carries the paired Fast-minus-Slow
  contrast on every fitted urgency parameter. The fourteen models, why each is
  included, and the shared conventions: "Model specification," below.

### `behavior/analyses/individual.py`

- `individualprofile`, `individualcorrelations` — subject-level SAT
  adjustment, log-odds criterion slope
  (`criterion_slope_log_odds_per_second`), first-order criterion slope,
  evidence sensitivity, accuracy, and lapse rate, correlated pairwise.
  `behavior characterization --neural-metrics` will additionally join a
  subject-level MEG table into `individualprofile`; nothing reads those
  columns yet, and no figure draws them.
- `speciescomparison` — DT by class, SP at decision by class, criterion
  decline, and the urgency-gating results (the model's advantage over
  integration, its fitted urgency growth, and that growth's
  Fast-minus-Slow contrast). Values from the papers are not reproduced in
  code; see Findings, below, for
  measured values.

## Figures

`meg-tokens report behavior --figures <keys or groups>` renders the figure
battery; `--list-figures` prints the full registry. The rules every figure
obeys, the output/sidecar contract, and the result families that get no figure
are in "Figure conventions and output contract" below. The registry contains 26
figures. F01-F18 are numbered in scientific-narrative order (foundation,
commitment policy, mechanistic adjudication, sequential adaptation, individual
differences) rather than implementation order; F19-F21 and F23 are report
composites (group `report`) built from the panels of F02-F04, F05-F07, F08-F09
and F10-F12. F22 is a report figure with no single-figure counterpart; F24-F26
are the report's model figures (Section 4 and its supplement). F-numbers are not durable identifiers; cite the figure key when a
reference has to survive.

| F# | Key | Derivative(s) | Shows |
| :--- | :--- | :--- | :--- |
| F01 | `summary-cohort` | `summary`, `lapses`, `extremedt` | Cohort composition and data quality |
| F02 | `conditionorder-balance` | `conditionorder`, `conditionorderstats` | First-block counterbalancing (between-subject) |
| F03 | `choiceside-asymmetry` | `choiceside`, `choicesidestats` | Left − right asymmetry in choice, decision time, accuracy |
| F04 | `timeontask-drift` | `timeontaskstats`, `withinblockdecile`, `trialfeatures` | Session and within-block drift |
| F05 | `conditionclass-anova` | `conditionclass`, `conditionclassstats`, `conditionclasscontrasts` | Decision time and accuracy by condition x difficulty |
| F06 | `dtdistribution-condition` | `dtdistribution`, `dtdistributionstats`, `dtgeometry`, `groupstats` | Decision time, Fast vs. Slow (`dt_ms`, not `rawRT`) |
| F07 | `dtdistribution-class` | `dtdistribution`, `dtdistributionstats`, `groupstats` | Decision time by trial class |
| F08 | `spdcumulative-class` | `spdcumulative`, `groupstats` | SPD at decision, cumulative by class |
| F09 | `criterionscale-comparison` | `criterionscale`, `criterionscaleprofile`, `criterionscalestats` | Evidence criterion vs. decision time, on the first-order and exact-posterior scales |
| F10 | `conditionalaccuracy-caf` | `conditionalaccuracy` | Conditional accuracy by trial class, observed vs. class-adjusted |
| F11 | `continuousevidence-effects` | `continuousevidenceprofile`, `continuousevidencestats` | Early evidence by trial class (incl. unclassified trials) |
| F12 | `reversecorrelation-kernel` | `reversecorrelation`, `reversecorrelationstats` | Psychophysical kernel by token jump |
| F13 | `ssmcomparison-model` | `ssmcomparison`, `ssmcomparisonstats`, `ssmtimecourse`, `ssmdistributioncheckstats`, `ssmheldout`, `ssmheldoutstats`, `ssmheldoutpairwise` | H1: the models' criterion, decision variable and absolute fit (A-C), then the adjudication in sample and out (D-F) (token-lead models; the log-odds versions are F22) |
| F14 | `ssmcomparison-urgency` | `ssmcomparison`, `ssmcomparisonstats`, `ssmboundaryaudit`, `ssmrobustnessstats` | H2: all four urgency parameters Fast vs. Slow, and the contrast on the one that moves against its robustness refits |
| F15 | `ssmparameterrecovery-identifiability` | `ssmparameterrecovery`, `ssmparameterrecoverystats`, `ssmmodelrecoverystats` | Parameter and model recovery in the fitted region: the contested pair against truth, every model × parameter correlation, the selection confusion matrix, and recovery against solver resolution (token-lead models; the log-odds versions are F22) |
| F16 | `posterror-slowing` | `posterror`, `posterrorstats` | Post-error slowing and pre-error speeding, and the two conventional measures that combine them |
| F17 | `choicehistory-effects` | `choicehistory`, `choicehistorystats` | Win-stay/lose-shift and side autocorrelation |
| F18 | `individualcorrelations-structure` | `individualprofile`, `individualcorrelations` | Correlation matrix (A) and the five strongest significant cells (B–F) |
| F19 | `designchecks-summary` | `conditionorder`, `conditionorderstats`, `choiceside`, `choicesidestats`, `withinblockdecile`, `trialfeatures` | F02-F04 in one figure: condition order (A), left − right choice, decision time and accuracy (B-D), decision time over blocks (E) and within blocks (F) |
| F20 | `timing-summary` | `conditionclass`, `dtdistribution`, `dtdistributionstats` | F05-F07 in one figure: decision time (A) and accuracy (B) by condition and trial class, Fast and Slow quantiles (C), quantiles by trial class (D) |
| F21 | `commitment-summary` | `spdcumulative`, `criterionscale`, `criterionscaleprofile`, `criterionscalestats` | F08-F09 in one figure: success probability at decision by class (A), evidence at commitment against decision time on the first-order (B) and exact-posterior (C) scales, criterion slopes on both (D) |
| F22 | `ssmcomparison-evidence` | `ssmheldoutstats`, `ssmheldoutpairwise`, `ssmmodelrecoverystats` | The six rules on the token lead and on the log odds of winning: held-out fit against the lead integrator (A), log odds minus lead per rule (B), urgency against a fixed threshold on filtered evidence on each input (C), model recovery for the log-odds models (D) |
| F23 | `evidenceuse-summary` | `conditionalaccuracy`, `continuousevidenceprofile`, `continuousevidencestats`, `reversecorrelation`, `reversecorrelationstats` | F10-F12 in one figure for reports: accuracy by decision-time bin and class (A), pooled observed vs class-adjusted (B), decision time and accuracy by the chance of winning after 3 tokens (C, D), kernel by jump (E), Fast − Slow weight per jump (F) |
| F24 | `ssmcomparison-summary` | `ssmheldoutstats`, `ssmheldoutpairwise`, `ssmcomparison`, `ssmcomparisonstats` | The model section in one figure for reports, with the report's model names: F22 A-C (A-C); urgency scale, urgency onset and drift scale of multiplicative urgency, Fast vs. Slow (D-F; F14 B, C and A) |
| F25 | `ssmparameterrecovery-summary` | `ssmmodelrecoverystats`, `ssmparameterrecoverystats` | Recovery of all fourteen models for reports, with the report's model names: datasets simulated from each model by the model BIC selects, as counts (A); correlation between true and recovered values for every parameter of every model, italic where the 95% CI includes zero (B) |
| F26 | `ssmcomparison-fitchecks` | `ssmdistributioncheckstats`, `ssmcomparisonstats`, `ssmrobustnessstats` | Model checks for reports: observed minus predicted decision time at the 10th, 50th and 90th percentiles, correct and error trials, six rules on the token lead (A) and on the log odds (B); the Fast − Slow urgency-scale contrast in the main fit and each robustness refit (C) |

## Figure conventions and output contract

Rules that hold for every figure in the battery, and that any new one must
obey. They are cheap to state and expensive to retrofit.

### Invariants

1. **The plotting layer never computes an inferential statistic.** Any `t`,
   `p`, `F`, `df`, `dz`, `ηp²`, `r` printed on a figure is read from a
   derivative. The plotting layer may compute only display quantities: means,
   SEMs, within-subject confidence intervals, kernel densities, binned means,
   quantiles of already-persisted subject-level values, and an OLS line with
   its band. This is what keeps a figure from ever disagreeing with the
   Findings above.
2. **Decision time is `dt_ms`, never `rawRT`.** The motor baseline is already
   subtracted in Stage 2.
3. **Trial-level layers select `primary_analysis_eligible == True` and finite
   `dt_ms`** — the same selection the analyses used. Any deviation is recorded
   in the sidecar.
4. **`unclassified` trials are excluded from class-keyed panels**, and the
   exclusion is stated in the caption and sidecar. They are 43.0% of trials;
   silently dropping them is not acceptable, and neither is drawing them as a
   fourth class. **One deliberate exception, F10** (`conditionalaccuracy-caf`):
   its claim is that the pooled line *is* the class lines weighted by their
   share of each bin, and that arithmetic cannot be shown while omitting
   41–45% of the weight in every bin. Any further exception needs the same
   kind of argument, not this one as precedent.
5. **Case normalisation.** `trialfeatures.condition` is `Fast`/`Slow`/`RT`;
   every group derivative uses `fast`/`slow`. Normalise with `.str.lower()` at
   every join. `RT`-condition rows never enter a behavioral figure.
6. **Repeated-measures contrasts are drawn as paired/slope plots, not bars.**
   Bars hide the within-subject pairing every contrast is built on.
7. **Identity is never carried by colour alone.** Every multi-series panel has
   a legend, and ≤ 4 series are additionally direct-labelled or distinguished
   by marker/line style.
8. **No multiplicity correction is applied, anywhere**, matching
   `docs/data_contract.md` ("Contrasts are never chosen from observed results
   and receive no multiplicity correction"). Every sidecar records
   `"multiplicity_correction": "none"`, and panels with more than three
   contrasts state it in the annotation block or their caption.
9. **Non-convergence is shown, not hidden.** Where a derivative carries a
   `converged` column (`ssmcomparison` among the live ones), non-converged
   rows are excluded from the drawn estimate and the retained *n* is printed
   on the panel.

### Drawing conventions

- **Error bars and bands are 95% confidence intervals, in every figure.** When the
  groups drawn are compared within participants (conditions, classes, time points,
  percentiles), the interval is within-participant (Cousineau-Morey,
  `within_subject_error`); for a single quantity per participant, or between
  groups of participants, it is the t interval across participants. SEM is never
  drawn. Spread (box plots, interquartile ranges) is labelled as spread, never as
  an error bar.
- Numeric tick labels stay visible; reduce their *number* rather than hiding
  them. Tick marks themselves are removed globally.
- Use `Δ = value [unit] marker` for compact comparison brackets, and only for
  a genuine contrast — a correlation or a rate labelled `Δ` claims a
  comparison that was never made. Significance is a marker (`***`, `n.s.`),
  not a spelled-out p; the exact `t/df/p/dz` belongs in the derivative and
  sidecar.
- Correlations print without their leading zero (`-.81`), as p-values do.
- Long annotations must be designed for the actual panel width. They can make
  `constrained_layout` collapse an axis even when the text is technically
  drawable. Two short lines usually beat one long one.
- Put exclusions and methodological caveats in the sidecar or the caption
  rather than overcrowding a title.
- Subject-balanced bin means, repeated-measures trajectories and
  subject-coefficient summaries also use 95% CIs (within-subject or across
  subjects, as above).
- The type scale lives in `reports/style.py`'s rc block. Axis labels, titles,
  ticks and legends are never resized at a call site; only the three in-panel
  constants (`SIGNIFICANCE_PT`, `ANNOTATION_PT`, `DENSE_PT`) apply there.
- **A passing synthetic report test is necessary but insufficient.** Regenerate
  every changed figure from the real derivatives, render its PDF, and look at
  the image.
- A display rule belongs to the *variable* it filters, not to the figure it was
  first written for. A cohort-fraction threshold suits a **continuous**
  predictor whose tail thins gradually; applied to a predictor with a handful
  of **design levels** it deletes whole stimulus configurations. Before reusing
  a threshold, check which kind the new variable is.

### Result families with no figure — and why

| Family / derivative | Disposition |
| :--- | :--- |
| `trialfeatures` | Not a result. It is the trial-level layer behind the distribution, drift, criterion, posterior, and continuous-evidence figures. |
| `groupstats` | Not a figure of its own; its rows are drawn as figure annotations. Drawing a table as a chart adds nothing. |
| `extremedttrials` | Summarized as subject counts in the cohort-composition panel; the per-trial derivative needs no figure of its own. |
| `speciescomparison` | Every one of its ten rows is already drawn in the act that produced it (F07, F08, F09, F13, F14); why it gets no figure of its own is in "Cross-species translation". The derivative is still computed. |
| `ssmtrialpredictions` | Trial-level model-derived regressors for the MEG join (`criterion_at_decision`, `decision_variable_at_decision`, `predicted_accuracy`), not a behavioural result. Revisit when the source-space features they join to exist. |
| `individualprofile` × MEG metrics | No figure: there is no subject-level MEG table, and its r/p would have to be computed in the plotting layer against rule 1. `behavior characterization --neural-metrics` performs the analysis-side join. |
| Response vigor | Movement time is not recorded (Known Issues, Stage 1); nothing must be plotted against the null field. |

### Output format, naming, sidecars

**Formats.** Two files per figure, same stem: `.pdf` (vector,
`pdf.fonttype = 42`, the publication artefact) and `.png` (raster at
`dpi = 400`, for quick viewing). `--formats` may narrow this; `.svg` is
accepted for figures destined for hand-editing.

**Path.** `<root>/derivatives/sub-group/fig/sub-group_task-tokens_desc-<analysis>-<view>_behavior.pdf`,
where the figure key `<analysis>-<view>` becomes the `desc` entity so a figure
file names its own source, and `<analysis>` is the derivative that supplies its
statistics. Both segments are lowercase alphanumeric and are recorded verbatim
in the sidecar (`analysis`, `view`), under the `desc` rule of
`docs/data_contract.md` ("Paths and filenames"), which a test enforces.

**Sidecars.** One per figure, written with `save_sidecar`. Note the collision
and use it deliberately: `io.sidecar_path` calls `Path.with_suffix(".json")`,
so `…_behavior.pdf` and `…_behavior.png` map to the *same* `…_behavior.json`.
Write the sidecar once, after all formats, and list them in a `formats` field;
never call `save_sidecar` per format.

```json
{
  "stage": "behavior_report",
  "figure": "<analysis>-<view>",
  "analysis": "<analysis>",
  "view": "<view>",
  "kind": "<what the figure is, not what it found>",
  "title": "<figure title, matching the registry>",
  "source_derivatives": ["/abs/.../desc-<analysis>_beh.tsv"],
  "columns_read": {"<derivative>": ["<exactly the columns the builder reads>"]},
  "statistics_source": "<derivative>[<the filter that selects the rows drawn>]",
  "subjects": ["H01", "..."],
  "n_subjects": 32,
  "palette": {"<series>": "#008300"},
  "significance_convention": "*** p<.001, ** p<.01, * p<.05, n.s. otherwise",
  "multiplicity_correction": "none",
  "caveat": null,
  "formats": [".pdf", ".png"],
  "dpi": 400
}
```

`columns_read` is not decoration: it makes "which variable is this figure
actually showing?" answerable without reading code. A test asserts that `dt_ms`
appears, and `rawRT` does not, in the decision-time figures' sidecars.

## Known Issues (Stage 0–1)

Data-quality issues inherited from the original recording and parsing code,
how each was handled, and its impact.

### Stage 0: Raw BIDSification

| Issue | Handling | Impact |
| :--- | :--- | :--- |
| 3 non-standard `.tdms` filenames (scratch fragments: H03 `temp_180214.tdms`, H18 `temp_181024.tdms`, H23 `temp_181121.tdms`) | Explicit `behavior_ignore_files` allowlist; any other non-matching file still errors | 320/323 retained runs |
| H01, H05 raw-session duration counts don't match 8-Slow/Fast + 2-RT | `KNOWN_SESSION_OVERRIDES`, cross-referenced against the acquisition notebook (H01 labeled `Pilot01` there); fingerprint independently reproduces all 17 entries | H05 RT1 confirmed unmatched — real gap, not ambiguity |
| H01 headshape not found on any known drive | Left `not_found` / review | No headshape derivative for H01 |
| H01 Slow3, H06 Slow2, H10 Fast2: Start-pulse count mismatch at the trailing boundary | `KNOWN_TRAILING_TRIAL_MISMATCHES`, staged with a note instead of sent to review | 3 runs recovered |
| H06 Start/Go trigger codes swapped vs. every other subject | `SUBJECT_TRIGGER_CODES` in `meg_bids.py` (event code `524288` is Start for H06, `262144` elsewhere) | H06 matches and epochs correctly |

Permanent gaps — H05 RT1 (no raw MEG counterpart; excluded from H05's
MEG-joined analyses) and empty-room, H07/H10 anatomy, and H26/H27's corrupt
empty-room (redirected to `_02.ds`) — are in `docs/data_contract.md`, "Known
dataset gaps".

### Stage 1: Behavioral Log Parsing

| Issue | Handling | Impact |
| :--- | :--- | :--- |
| 226 trials never started (`nOutcome==7003`, no go cue) | Retained in Stage 1; excluded from behavioral counts and MEG event matching | Post-error adjacency corrected: post-correct means changed for 16 subjects, post-error for 5 (largest shifts in classical post-error slowing on current `trialfeatures`: H08 −11.20 ms, H25 +9.44 ms, H11 −8.59 ms) |
| Movement time not recorded — `tEnterCenter`/`tExitCenter` written from the same LabVIEW event | Both fields retained; no movement measure computed | Response-vigor analysis omitted, not implemented against a null field |
| `nTrialIndex` doesn't order blocks within a session (session-scoped counter, resets inconsistently) | Block/session-drift analyses use `nInitialTime` (session clock) instead | Correct block order; confirms Fast/Slow blocks interleave |
| LabVIEW scientific-notation probabilities near 0/1 misparsed by the original parser | Parser hardened: signed/exponent notation, float-zero tolerance, `[0,1]` range check, equal-length array check | 881 out-of-range values found, 870 corrected, 11 dropped/misaligned; no historical label, DT result, or trial count changed |
| Classifying by chosen-target `nProb` (original/preprint method) is response-confounded | Classify by the correct-target profile from `sTokenDirs` instead; recorded labels (`e`/`a`/`m`) preserved verbatim, deterministic rule applied only to random (`x`) trials | See Findings, below |

## Findings

Ordered as a scientific argument, not by figure number:

- Cohort composition and data quality first.
- Checks on block order, response side, and time on task next.
- The classification reference frame used by the class-based results.
- Finally the condition, difficulty, distribution, and confidence results.

### Cohort and trial composition

**Result.**

- 32 subjects, **16,324 started-and-chosen task trials** (`summary`), 460–555
  per subject (median 516). Every subject contributes to every condition and
  every difficulty class; no cell is empty.
- Fast blocks hold more trials than Slow (240–323 vs. 211–241 per subject)
  because each Fast trial is shorter and block duration is fixed. **This is a
  design property, not an imbalance to correct** — but it makes any
  between-condition *count* confounded, which is why the preprint's
  error-count comparison is not reproduced (see "Deliberate deviations",
  below).
- **Decision time is available for 99.92% of trials** (16,324 of 16,337; at
  most 3 trials lost per subject), so no analysis in this document is
  meaningfully restricted by DT availability.
- Difficulty composition: easy 4,098 (25.1%), ambiguous 3,483 (21.3%),
  misleading 1,718 (10.5%), **unclassified 7,025 (43.0%)**, 198–237 per
  subject. The unclassified share is large and is drawn explicitly in the
  figure; class-keyed analyses run on the 57% that carry a class.
- Accuracy 78.5–90.1% (mean 83.7); motor baseline 367–575 ms (mean 449).
  Motor baseline does not track accuracy across subjects (r = +0.24,
  p = .19), so subtracting it does not import a performance confound into
  decision time.
- 226 trials were never started (`nOutcome == 7003`, no go cue), up to 54 in
  one subject; they are excluded from every count above.

**Interpretation.**

- The cohort is balanced enough that no analysis here needs weighting or
  exclusion: `subject_exclusions = []` throughout (`docs/meg.md`, Subject
  Exclusion).
- Two composition facts do real work later, and both are properties of the
  design rather than defects: the Fast/Slow **trial-count** asymmetry (which
  invalidates count-based condition comparisons) and the 43% **unclassified**
  share (which is why class-keyed panels carry a smaller *n* than
  condition-keyed ones).


**Data quality.**

- **Lapses are negligible.** 13 of 16,337 started trials (0.08%) ended
  without a response — 6 `7006` (reaction time too long), 7 `7011`
  (delay-1 error). 22 of 32 subjects have zero; the maximum is 3 (`lapses`).
- **Extreme decision times are rare and one-sided.** 59 of 16,324 (0.36%)
  exceed 5 robust MAD from the subject's own median (`extremedt`). **Every
  one is slow-side** (z from 5.0 to 24.4); there is not a single fast-side
  extreme. They split 32 Slow / 27 Fast, so they are not a property of one
  condition.
- They are concentrated: 17 of 32 subjects have none, and **H20 alone
  contributes 27 of the 59** (46%), H21 nine, H26 five.
- **Four anticipations** (dt < 0) exist across 4 subjects; none reaches the
  5 MAD threshold. **Nothing is removed** — extremes are flagged and listed
  per trial (`extremedttrials`), never dropped.
- The one-sidedness is expected rather than suspicious: decision time is
  bounded below by the motor baseline and above by the 15-jump deadline, so
  the distribution has a long right tail and no room for a symmetric one.
- **H20 is worth naming but not excluding.** Contributing 46% of the extremes
  is an outlier in *variability*, not in central tendency, and the MAD
  criterion is per subject, so the flag already accounts for that subject's
  own scale. Any analysis sensitive to tail behaviour should check its
  influence explicitly.

Figure: `summary-cohort` (F01) — panel E carries the quality census, folded
in from a standalone figure because it asked the same question of the same
subject rows.

### Block order does not explain the Slow − Fast effect

**Result.**

- Subjects were counterbalanced on which condition they met first: 15
  Fast-first, 17 Slow-first (`conditionorder`, assigned from
  `initial_time_ms`, not run numbers).
- **The Slow − Fast effect holds independently in both order groups**, which
  is what counterbalancing has to establish (`conditionorderstats`, rows with
  `test = one_sample_vs_zero`; these are the markers drawn on the figure):

| First block | n | Slow − Fast | 95% CI | t | p | positive |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: |
| Fast-first | 15 | +104.1 ms | [24, 185] | 2.77 | .015 | 12/15 |
| Slow-first | 17 | +147.3 ms | [105, 189] | 7.44 | 1.4e-6 | 16/17 |

- The two groups do not differ reliably (Welch t(21.4) = −1.02, p = .32), and
  neither does baseline decision time in either condition (Fast p = .63,
  Slow p = .85; `conditionorderstats`).
- **That null is not evidence of balance, and is reported as a bound.** The
  90% CI on the between-group difference is [−116, +30] ms
  (`conditionorderstats`, `test = welch_bound`), so the test
  excludes only order effects larger than **~116 ms — about the size of the
  Slow − Fast effect itself (127 ms)**. It fails a TOST at d = ±0.8 and
  passes only at d = ±1.0. At n = 15 vs 17 this comparison cannot demonstrate
  balance and should not be quoted as if it had.

**Interpretation.**

- The design claim that survives is the within-group one: whichever condition
  a subject started on, they showed the effect. That is sufficient for F06 —
  the proportional stretch is not an artifact of practice or order.
- The between-group comparison is uninformative in both directions. It gives
  no reason to suspect an order effect and no power to rule a moderate one
  out; the honest statement is that this dataset cannot resolve it. A
  numerically larger effect in the Slow-first group (147 vs 104 ms) is well
  inside that uncertainty.

Figure: `conditionorder-balance` (F02).

### Response side: no bias in choice, accuracy, or decision time

**Result.**

- Side 1 is the right target, answered with the right hand; side 2 the left.
  Every task log places target 1 at 0°, 65 px right of centre, and target 2
  at 180° (323 of 323 files), and tokens of direction 1 land on the right;
  presses on side 1 drive the left motor cortex in 31 of 32 subjects
  (`docs/meg.md`, Source reconstruction); the original analysis scripts
  name side 2 left.
- Left and right are balanced on all three measures
  (`choiceside`, `choicesidestats`, paired per subject, n = 32):

| Measure (left − right) | Δ | t(31) | p | 90% CI |
| :--- | ---: | ---: | ---: | :--- |
| choice proportion | −0.016 | −1.14 | .263 | [−0.040, +0.008] |
| accuracy | −0.002 | −0.16 | .877 | [−0.020, +0.017] |
| decision time | +9.8 ms | 0.94 | .354 | [−7.9, +27.5] |
| decision time, Fast | +0.3 ms | — | .979 | — |
| decision time, Slow | +18.9 ms | — | .250 | — |

- All three are bounded, not merely non-significant: the choice bias is
  within ±0.04 (≈4 percentage points), the accuracy difference within ±0.02,
  and the decision-time difference within ±28 ms. None passes a TOST at
  dz = ±0.5, so a small asymmetry is not excluded — but nothing approaching
  a side preference survives.
- One subject sits outside the plotted decision-time range: H21 at −239 ms
  under Slow, running opposite to the group (right *slower*), which pulls the
  group mean toward zero.

**Interpretation.**

- Subjects did not prefer a side, were not more accurate on one, and are not
  reliably faster with one hand once the motor baseline accounts for the
  hand. The two-alternative design is balanced in every way that would bias
  a choice analysis.
- **This is the result of a correction, not the raw data.** A single pooled
  motor baseline gives +22.8 ms, p = .023 — the right hand's shorter motor
  latency, not slower deciding on the left. See "Deliberate deviations from the preprint's analysis,"
  below.
- A residual ~10 ms remains, and the bound cannot exclude it. It is small
  relative to the Fast/Slow effect (127 ms) and common to both conditions,
  so it cannot generate that effect — but lateralised motor preparation is
  measured directly in the MEG analyses, and a ~10 ms per-hand offset is
  worth carrying there.

Figure: `choiceside-asymmetry` (F03).

### Time on task: faster across the session, slower within each block

**Result.**

- Fitted per subject with session-block order, within-block position and a
  Fast/Slow indicator in one model (`timeontask`, `timeontaskstats`, n = 32):

| Term | Slope | t(31) | p | dz |
| :--- | ---: | ---: | ---: | ---: |
| per session block | **−35.8 ms** | −4.14 | 2.5e-4 | −0.73 |
| per within-block trial | **+3.06 ms** | 7.95 | 5.7e-9 | 1.41 |

- Roughly −272 ms across eight task blocks against +180 ms across a 60-trial
  block: practice between blocks, fatigue or disengagement within them.
- **The session decline is a learning curve, not a steady drift.** Blocks 1→3
  account for −198 ms (t(31) = 4.61, p = 6.6e-5); blocks 3→8 for only −73 ms
  (p = .27). The linear coefficient understates the early change and
  overstates the late one. Both conditions show the same shape (panel A).
- **The decline is decisional, not motor.** Motor baseline is a single
  per-subject constant, so in principle motor learning could masquerade as
  decision-time drift — but the two RT runs sit at different points in the
  session and show no change: 451.9 → 446.5 ms, Δ = −5.4 ms, 95% CI
  [−19.7, +8.9], p = .45. Motor effects larger than ~20 ms are excluded,
  against a session drift of 199 ms.
- **Neither slope differs Fast vs. Slow, and here the null is informative.**
  Session drift Δ = −10.4 ms/block, 90% CI [−25.7, +4.9] — the difference is
  bounded well below the drift itself (35.8 ms). Within-block drift
  Δ = +0.25 ms/trial, 90% CI [−1.16, +1.66], against a slope of 3.06. Time on
  task acts on both conditions alike, so it cannot generate the Fast/Slow
  contrast in F06.
- **The confound is confined to within-block position.** Trial class is
  balanced across *session blocks* — 25.1% easy / 21.4% ambiguous / 10.5%
  misleading in every one of the eight — and the session slope is unchanged
  by class controls (−35.90 → −35.82 ms/block). Panel A is clean.
- **Composition accounts for at most 13% of the within-block slope.** Trial
  class is *not* uniformly distributed across within-block positions — the
  first decile is 29% easy with almost no ambiguous trials, the second is 25%
  ambiguous with almost no easy — and easy trials are ~450 ms faster.
  Re-fitting with trial-class controls drops the slope from **+3.08 to +2.68
  ms/trial** (95% CI [1.85, 3.52], t(31) = 6.56, p = 2.5e-7; the reduction
  itself reliable at t(31) = 6.13, p = 8.5e-7). The uncontrolled +3.08 is that
  re-fit's own baseline; the +3.06 in the table above comes from the pooled
  model, which also carries the Fast/Slow indicator.
  Both numbers are bounds rather than point estimates. Class and position are
  partially confounded, so removing per-class means also removes genuine drift
  lying between the classes — the adjustment can understate real fatigue but
  never overstate it. Read **+2.68 ms/trial as a floor on the positional
  effect and 13% as a ceiling on composition's share of the slope.**
- **Panel B shows a larger correction than 13%, and both are right.** The
  panel draws the class-adjusted profile against the observed one, so the
  compositional contribution is the gap between them: it shrinks the
  first-to-last rise from +254 to +150 ms (41%) and the group profile's total
  excursion from 296 to 190 ms (36%). The slope is a linear fit weighting all
  ten deciles equally; the rise and the excursion are endpoint and range
  measures, dominated by exactly the deciles where composition is most skewed
  — the class-imbalanced first two and the decile-6 peak. Quote the 13% for
  the slope and the panel numbers for the shape; neither is the compositional
  share of the other.
- **The within-block profile is not linear.** Each subject's decile profile
  is projected onto the orthogonal polynomials above the line, and Hotelling's
  T² tests those eight components together (`withinblockdecilestats`, term
  `nonlinearity_omnibus`); each subject's quadratic coefficient gives the
  curvature (`curvature_ms_per_decile_squared`). The profile departs from a
  line (T² = 100.4, F(8, 24) = 9.72, p = 6.5e-6) and bends downward
  (curvature −3.43 ms per decile², t(31) = −4.02, p = 3.4e-4). 6 of 10 deciles
  depart from each subject's line at Bonferroni α = .005, the largest being
  +123 ms at decile 6. The linear coefficient is a summary, not a description
  of the shape.

**Interpretation.**

- For the story, the load-bearing point is the second one: time on task is
  common to Fast and Slow, so no result in F06, F07, F08 can be attributed to
  practice or fatigue. The bounds make that checkable rather than assumed.
- The class-scheduling confound is worth carrying forward as a caution about
  *any* within-block positional analysis on this dataset — position and
  difficulty are entangled by design, so a raw positional effect always
  mixes the two.
- The non-linear profile is not interpreted here. Its shape does not
  replicate across conditions — the group profile peaks at decile 9 in Fast
  and decile 6 in Slow (`withinblockdecilestats`, term `peak_decile`) — so it
  warrants a dedicated analysis before any account is offered. That peak
  decile is descriptive and deliberately carries no test: an argmax over ten
  noisy cells is grounds for withholding an interpretation, not for making
  one.

Figure: `timeontask-drift` (F04) — two panels: session drift by condition,
and the within-block profile observed against class-adjusted. The slopes and
their Fast-minus-Slow 90% intervals are quoted above, not drawn: the
informative content of both nulls is how tightly the difference is bounded
against the slope, which a caption states better than in-panel text. Panel B
reads its deciles and class adjustment from `withinblockdecile`, so the
numbers quoted above and the drawn curve come from the same table. F02-F04
and F19 share their panel functions, so the separate and combined versions
always match.

### Trial-classification reference frame

**Method.**

- Two candidate frames for classifying random (`x`) trials: the recorded
  runtime `nProb`, referenced to the *chosen* target (the original
  notebook's method), vs. a profile derived from `sTokenDirs`, referenced to
  the *correct* target.
- `SP_chosen = 1 - SP_correct` whenever the subject erred, so the chosen
  frame's class assignment depends on the response it is later used to
  explain — a circularity the design frame avoids.

Classification rule (reproduces all 5,224 recorded designed labels):

```python
if SP2 > 0.60 and SP5 > 0.75 and SP8 > 0.75:
    trial_class = EASY
elif SP2 == 0.50 and 0.40 < SP3 < 0.65 and 0.35 < SP5 < 0.65:
    trial_class = AMBIGUOUS
elif SP2 == 0.50 and 0.38 < SP3 < 0.40 and 0.35 < SP5 < 0.65 and SP11 == 1.0:
    trial_class = AMBIGUOUS
elif SP3 < 0.40:
    trial_class = MISLEADING
else:
    trial_class = UNCLASSIFIED
```

The chosen-frame rows below, and the 53.7%, 41.3% and 25.8% figures under
"Interpretation" and "Supporting evidence", apply the preprint's rule to the
logged `nProb`. They are kept as the record of the preprint's method; the
pipeline does not produce them, and the implemented classification does not
read `nProb`.

**Result.** Real dataset counts (32 subjects, 16,324 started-and-chosen
trials):

| Class | Implemented | Preprint |
| :--- | ---: | ---: |
| Easy | 4,098 (25.1%) | 26% |
| Ambiguous | 3,483 (21.3%) | 22% |
| Misleading | 1,718 (10.5%) | 11% |
| Unclassified | 7,025 (43.0%) | ~41% |

Random (`x`) trials, inferred: 2,244 easy, 1,831 ambiguous, **0 misleading**.

Mean decision time by class and frame (28-subject list, matching the
preprint's exclusions):

| Classification | Easy | Ambiguous | Misleading | Amb − Mis |
| :--- | ---: | ---: | ---: | ---: |
| Design frame, `'x'` only (implemented) | 1023.8 | 1415.2 | 1336.2 | +5.09 |
| Recorded labels only | 971.8 | 1400.4 | 1336.2 | +3.31 |
| Chosen frame, all trials (legacy) | 1037.1 | 1399.4 | 1563.6 | −5.18 |
| Preprint | 1028±59 | 1405±74 | 1433±79 | −1.84 |

**Interpretation.**

- The correct-target design frame is the valid method.
- Chosen-frame "misleading" is 53.7% genuine errors on easy/ambiguous
  stimuli, not misleading stimuli — the confound inflates its mean DT and
  produces the preprint's ambiguous-vs-misleading sign as an artifact, not a
  real effect.
- No random trial can be classified misleading under the design frame: after
  3 jumps the correct target never trails in a random sequence — a property
  of the stimulus set (`e` splits 3-0 always, `a` splits 2-1/1-2, `m` splits
  1-2 [n=1,706] or 0-3 [n=12], `x` only ever 2-1 or 3-0), not an error.
- `infer_random_classes=false` (recorded labels only, symmetric with the
  preprint's treatment of the random 60% as a non-category) gives the
  closest Easy-vs-Ambiguous match to the preprint (t=-15.12 vs -15.04);
  under it misleading is slightly *faster* than ambiguous — coherent, since
  misleading evidence invites early commitment while ambiguous evidence
  delays it.

**Supporting evidence.**

- The two frames mirror via
  `sp_correct = sp_chosen if nChoiceMade==nCorrectChoice else 1-sp_chosen`.
  Classifying by the chosen frame recovers only 41.3% of designed-misleading
  trials (25.8% of its assigned "misleading" trials are correct).
- Classification-rule signature `SP(2)=0.5, SP(3)=0.3872, SP(5)=0.623,
  SP(8)=0.7734` occurs in 641 designed-ambiguous and 381 designed-misleading
  trials; `SP(11)` separates them (`1.0` ambiguous vs. `0.6875`/`0.9375`
  misleading).

### Urgency and evidence quality are separable: the same stretch factor at every difficulty

**Result.**

- Group mean decision time (ms) and accuracy per cell (`conditionclass`,
  n = 32):

| Condition | Easy | Ambiguous | Misleading |
| :--- | ---: | ---: | ---: |
| Fast | 981 / 0.992 | 1367 / 0.767 | 1305 / 0.390 |
| Slow | 1094 / 0.983 | 1518 / 0.779 | 1427 / 0.359 |

- Both factors act strongly and independently on decision time
  (`conditionclassstats`; 2 × 3 repeated-measures ANOVA, n = 32):
  condition ηp² = .51, difficulty ηp² = .90, both p < .001. **These are the
  log-scale effects**, the scale the interaction is judged on below; on raw milliseconds they are .50 and .86.
- Decision time is **non-monotonic in difficulty**: ambiguous is the slowest
  class, slower than misleading by 63 ms (Fast) and 91 ms (Slow), even though
  misleading is by far the least accurate. Time-to-decide and
  probability-correct come apart — pursued in F07.
- The interaction depends entirely on the scale it is tested on, and only one
  scale asks the right question:

| Interaction tested on | F(2, 62) | p | ηp² |
| :--- | ---: | ---: | ---: |
| decision time in ms | 1.20 | .307 | **.037** |
| **log decision time** | 0.06 | .938 | **.0021** |

- Condition shifts decision time by a *factor*, not by a constant (F06), so
  the millisecond interaction tests a model already known to be wrong. On the
  log scale — where the interaction asks whether Fast→Slow scales every
  difficulty by the same amount — the residual effect is 18× smaller and
  essentially zero.
- Stated positively, the per-class stretch factors are near-identical while
  the millisecond effects are not (`conditionclasscontrasts`; the factor is a
  geometric mean, tested and bounded on log ratios to match the log-scale
  interaction above):

| Class | Slow − Fast | Slow ÷ Fast | 95% CI on the factor |
| :--- | ---: | ---: | ---: |
| easy | +113 ms | 1.126 | [1.081, 1.172] |
| ambiguous | +151 ms | 1.121 | [1.080, 1.164] |
| misleading | +122 ms | 1.117 | [1.052, 1.187] |

- The three intervals overlap almost entirely and all exclude 1.0: each class
  stretches reliably, and by an indistinguishable amount.
- Bound on the residual additive interaction: easy-vs-misleading
  difference-of-differences = −9.3 ms, 90% CI [−54.1, +35.5] ms
  (`conditionclasscontrasts`, term `additive_interaction_ms`). Quote it as a bound on an
  effect argued to be absent, never as evidence for the null.
- **Accuracy shows no condition effect** (ηp² = .04, p = .26), and no
  interaction (ηp² = .06, p = .15). Difficulty dominates it (ηp² = .95,
  p < .001), as designed: easy ≈ 0.99, ambiguous ≈ 0.77, misleading ≈ 0.37.
- Misleading accuracy is **significantly below chance** (0.375, 95% CI
  [0.331, 0.418], t(31) = −5.83, p = 2.0e-6; `conditionclasscontrasts`, term
  `accuracy_vs_chance`, pooled over Fast and Slow since the class definition
  is a stimulus property), which is what the class definition demands rather
  than a performance failure: early evidence points at the wrong target
  (`SP3 < 0.40`), and behaviour follows it. This is a direct check that the
  design-frame classification is selecting the trials it claims to.

**Interpretation.**

- The urgency manipulation rescales the deliberation clock **by the same
  factor regardless of evidence quality** — 1.117 to 1.126 across three
  classes that differ by 400 ms in mean decision time. Urgency and evidence
  quality are separable knobs, which is what licenses treating F06 (rate) and
  F07 (shape) as distinct effects rather than one effect seen twice.
- This is a positive claim, not a failure to detect an interaction: the
  log-scale result shows the multiplicative description leaves essentially
  nothing unexplained.
- Subjects took ~11% longer under Slow and were **no more accurate for it**.
  Read cautiously: accuracy here is largely fixed by the stimulus (easy is at
  ceiling, misleading below chance by construction), so there may have been
  little accuracy available to buy. The defensible statement is that the
  manipulation moved time without moving accuracy — see "Deliberate
  deviations from the preprint's analysis," below, for why the preprint's
  error-count comparison suggests otherwise.

Figure: `conditionclass-anova` (F05). The panels draw the Fast and Slow means only;
the ANOVA effects, stretch factors and interaction bound above are quoted, not drawn.

### Fast vs. Slow stretches decision time proportionally, rather than adding a fixed delay

**Result.**

- Slow decisions take ~11% longer than Fast: **1186 ± 70 ms (Fast) vs.
  1314 ± 66 ms (Slow)**, t(31) = −6.19, p = 7.1e-7, dz = −1.09, n = 32
  (`dtdistribution`, `groupstats`).
- Every quantile moves, but by a common *factor*, not a common number of
  milliseconds (`dtdistributionstats`):

| Quantile | Fast | Slow | Slow − Fast | Slow ÷ Fast |
| :--- | ---: | ---: | ---: | ---: |
| q10 | 678 ms | 757 ms | +80 ms | 1.127 |
| q25 | 867 ms | 966 ms | +99 ms | 1.131 |
| q50 | 1128 ms | 1255 ms | +127 ms | 1.139 |
| q75 | 1441 ms | 1601 ms | +160 ms | 1.128 |
| q90 | 1767 ms | 1915 ms | +148 ms | 1.091 |

Both right-hand columns aggregate *per subject*, not across group means:
Δ is the mean of each subject's difference, and the ratio is the geometric
mean of each subject's ratio (the estimator matching the log-ratio test
below). Dividing the two group-mean columns instead gives ~1.11 and is not
the quantity tested.

- **Not a fixed delay.** The millisecond gap nearly doubles from the fast end
  to the slow end: Δq90 vs. Δq10, t(31) = 2.42, p = .021.
- **Consistent with a stretch.** The ratios do not differ across quantiles:
  log-ratio q90 vs. q10, t(31) = −1.60, p = .119, 95% CI [−0.073, +0.009].
  Both tests, the spread comparison below, the KS ladder and the stretch
  factor come from `dtgeometry`/`dtgeometrystats`, which run this same
  delay-versus-stretch-versus-shape protocol on every contrast in F06 and
  F07. The stretch row is a non-rejection and must be quoted as the bound
  above, never as evidence the ratios are identical.
- **Spread agrees.** A delay moves the mean without touching the SD; a
  stretch scales both. Giving each model its best per-subject fit (that
  subject's own delay `mean_slow − mean_fast`, or their own factor
  `mean_slow ÷ mean_fast`) and asking what it predicts for their Slow trials:

| | Observed Slow | Fixed delay predicts | Stretch predicts |
| :--- | ---: | ---: | ---: |
| SD | 487 ms | 447 ms (t(31) = 2.68, p = .012) | 500 ms (t(31) = −1.01, p = .32) |
| CV | 0.394 | 0.355 (t(31) = 2.52, p = .017) | 0.401 (t(31) = −0.50, p = .62) |

- The observed spread is therefore incompatible with a fixed delay and
  compatible with a proportional stretch.
- **Skewness decides nothing here** (0.89 vs. 1.05, p = .52). It is invariant
  under *any* positive linear transform, so both models predict no change —
  reported for completeness only. Its null *does* rule out a non-linear
  change: Slow occasionally derailing a trial into a long deliberation would
  have inflated it.
- **The per-subject KS ladder is decisive.** Two-sample KS on the full
  trial-level distributions (`trialfeatures`), chance at α = .05 being 1.6:

| Normalization applied before the test | Subjects with Fast ≠ Slow |
| :--- | ---: |
| none (raw decision time) | 19 / 32 |
| each condition's median **subtracted** | 6 / 32 |
| each condition's median **divided out** | 2 / 32 |

- Fitting each subject's five Slow quantiles as a multiple of their Fast
  quantiles gives a stretch factor of **1.117, 95% CI [1.071, 1.163]**
  (t(31) = 5.21 against 1, p = 1.2e-5; 27 of 32 subjects above 1).

**Interpretation.**

- q10/q50/q90 are each subject's trials sorted fastest-to-slowest, read at
  the 10th/50th/90th percentile — the fast end, the typical trial, the slow
  end. Two things could make all three later under Slow: something *added* to
  every trial (same milliseconds at each percentile), or the whole process
  *running slower* (same factor at each percentile, so late trials move more
  in absolute terms).
- The data reject the first and fit the second. **Slow does not delay
  decisions by 127 ms; it makes deliberation take ~11% longer.**
- **Why that matters.** A constant added to every trial is what a change in
  *non-decision time* looks like — and non-decision time is already removed
  here by subtracting each subject's motor baseline, so an additive account
  has nothing left to describe.
- A constant *factor* rescales the deliberation clock itself, which is
  exactly what changing the slope of a rising urgency signal does: a signal
  climbing more slowly crosses a given level proportionally later, stretching
  the distribution instead of translating it. The unchanged CV is that
  signature — pure time-rescaling preserves relative spread.
- **Converges with the model fit** by an independent route: urgency gating is
  favored over fixed-threshold integration (ΔBIC = −239.6, t(31) = −7.99,
  p = 5.0e-9, 30/32 subjects individually favoring it), and its growth rate
  differs Fast
  vs. Slow (`urgency_scale` Δ = −0.096, t(31) = −2.27, p = .030;
  `ssmcomparison`, `ssmcomparisonstats`). The proportional form is the more
  specific of the two predictions — integration with a moved threshold does
  not produce it.

**Scope.**

- "Proportional" describes the *group-level* pattern. Within a single subject
  the two models are not separable at this trial count: fitting each
  subject's five quantiles, the scale model's residual (54.9 ms) beats the
  shift model's (62.3 ms) in only 18 of 32 subjects, t(31) = −0.92, p = .37.
  The claim rests on the aggregate tests, not on per-subject model selection.
- A ratio depends on where zero sits. The origin here is decision onset with
  non-decision time subtracted out — the theoretically meaningful zero for a
  deliberation-rate claim, not an arbitrary one.

Figure: `dtdistribution-condition` (F06). The coefficient-of-variation comparison
above is quoted, not drawn; the panels carry the quantile markers and the Δ bracket.

### Decision time by trial class: difficulty changes the shape of the distribution, not just its location

**Result.**

- Easy trials are faster than both harder classes at every quantile, and the
  gap grows toward the tail (`dtdistribution`, `dtdistributionstats`,
  `stratum_type == "class"`):

| Contrast | q10 | q50 | q90 |
| :--- | ---: | ---: | ---: |
| Easy − Ambiguous | −316 ms, t(31)=−9.15, p=2.6e-10 | −420 ms, t(31)=−13.40, p=1.9e-14 | −459 ms, t(31)=−13.07, p=3.8e-14 |
| Easy − Misleading | −209 ms, t(31)=−6.32, p=4.9e-7 | −355 ms, t(31)=−11.30, p=1.6e-12 | −449 ms, t(31)=−10.55, p=8.8e-12 |

- The per-class distributions those contrasts are taken from, as group means
  of the subject-level statistics (`dtdistribution`, `stratum_type = class`):

| Class | Mean | q10 | q50 | q90 | Skew |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Easy | 1033 ms | 607 | 968 | 1510 | 1.21 |
| Ambiguous | 1434 ms | 923 | 1389 | 1969 | 0.73 |
| Misleading | 1358 ms | 816 | 1324 | 1959 | 0.46 |

  Easy is both the fastest and the most right-skewed; ambiguous and misleading
  are close in the tail and separate at the fast end, which is the contrast
  the next table tests.
- Ambiguous vs. misleading differs in kind, not just size — misleading is
  faster through the fast and typical range, but the two converge in the
  tail:

| Quantile | Δ (ambiguous − misleading) | t(31) | p |
| :--- | ---: | ---: | ---: |
| q10 | +107 ms | 5.65 | 3.3e-6 |
| q50 | +65 ms | 4.17 | 2.3e-4 |
| q90 | +10 ms | 0.31 | .76 (n.s.) |

- Applying the F06 geometry tests to each contrast (fixed delay, proportional
  stretch, or neither?) separates them cleanly (`dtgeometrystats`; 1.6 of 32
  subjects differ by chance at α = .05, recorded there as
  `n_expected_by_chance`). The per-subject KS ladder —
  subjects whose two distributions still differ after removing a per-class
  additive offset, or a multiplicative factor — is the decisive column:

| Contrast | Fixed delay? | Stretch? | KS raw → −median → ÷median |
| :--- | :--- | :--- | :--- |
| Easy vs. Ambiguous | no (p = .004) | no (p = .003) | 32/32 → 10/32 → 6/32 |
| Easy vs. Misleading | no (p < 1e-4) | **yes** (p = .67) | 29/32 → 10/32 → **0/32** |
| Ambiguous vs. Misleading | no (p = .014) | no (p < 1e-4) | 5/32 → 0/32 → 0/32 |

- **Easy vs. misleading is a clean ~1.33× stretch** (`dtgeometrystats`,
  term `stretch_factor`: 1.331, 95% CI [1.281, 1.381]; the least-squares
  slope of misleading's quantile ladder on easy's, through the origin).
  Dividing out a per-class factor leaves the two distributions
  indistinguishable in every subject (0/32).
- **Easy vs. ambiguous is neither.** Differences grow toward the tail
  (316 → 459 ms) while the ratios *shrink* (1.49 → 1.33), and both
  normalizations leave 6–10 subjects still differing, well above the 1.6
  expected by chance. That residual is a genuine change in distribution
  *shape*, not in location or scale.
- **Ambiguous vs. misleading is group-real but individually weak.** Only 5 of
  32 subjects show any distributional difference, and either normalization
  removes it entirely. The group contrasts aggregate a small effect that is
  consistent in *direction*, not a large one.

**Interpretation.**

- Easy trials carry strong, consistent evidence from early in the sequence
  (`SP2 > 0.60`, rising to `SP8 > 0.75` — see "Trial-classification reference
  frame," above), so the decision variable has almost nowhere to go but
  toward the correct target quickly.
- **Difficulty is a different kind of effect from Fast vs. Slow**, not the
  same one with another cause. Fast/Slow rescales the deliberation clock and
  leaves shape alone — the urgency-slope prediction. Difficulty does not
  behave that way.
- **Ambiguous trials are not "easy trials run slower."** They hover near
  chance (`SP ≈ 0.50`) for a variable, evidence-dependent stretch before
  anything resolves them, and that loitering has no counterpart on an easy
  trial to be stretched *from* — so the shape of the waiting-time
  distribution itself changes when evidence stops being informative.
- **Misleading trials do have a decisive trajectory**, just a delayed and
  reversed one (`SP3 < 0.40` before resolving correctly). The accumulator has
  something concrete to lock onto once it flips, so the same process runs on
  a slower clock — hence the clean stretch.
- Net: manipulating urgency changes the *rate*; manipulating evidence quality
  changes the rate for some contrasts and the *shape* for others.
- **Tail convergence** (ambiguous ≈ misleading at q90) fits urgency forcing a
  decision once neither class has resolved, at which point the specific
  trajectory stops mattering. This is an interpretation consistent with the
  pattern and with the urgency-gating result — not a statistical claim this
  analysis makes.

**The reverse, included.**

- This flips the published result. The preprint, using a response-confounded
  classification (see "Trial-classification reference frame," above), found
  ambiguous *faster* than misleading, and only marginally (t = −1.84,
  p = .077).
- Under the corrected design-frame classification the sign reverses and the
  effect is solid: **misleading is reliably faster than ambiguous** (t = 5.36,
  p = 7.7e-6 on the full-sample mean; `groupstats`). Mechanism and the 28-subject
  frame-by-frame comparison: "Trial-classification reference frame," above.

Figure: `dtdistribution-class` (F07).

### Success probability at decision: easy resolves at higher confidence; ambiguous and misleading resolve at similar confidence despite different timing

**Result.**

- SPD (success probability at decision) is the probability that the chosen
  target ends with at least 8 of the 15 tokens, given the tokens seen by the
  decision time (Cisek et al. 2009, Eq. 5), computed from the designed token
  sequence. The tokens seen are the jumps logged at or before the press minus
  the subject's simple RT for that hand. SPD measures how much evidence was in
  hand at commitment.
- Mean SPD per class (`summary`, `mean_<class>_spd`;
  `groupstats[analysis=spd]`):

| Class | Mean SPD | SEM |
| :--- | ---: | ---: |
| Easy | 0.792 | 0.011 |
| Ambiguous | 0.664 | 0.013 |
| Misleading | 0.647 | 0.006 |

| Contrast | Δ | t(31) | p | dz |
| :--- | ---: | ---: | ---: | ---: |
| Easy − Ambiguous | 0.129 | 18.39 | 3.1e-18 | 3.25 |
| Easy − Misleading | 0.145 | 18.52 | 2.5e-18 | 3.27 |
| Ambiguous − Misleading | 0.0164 | 1.85 | .074 | 0.33 |

- The cumulative distributions behind those means show the shape, not just the
  location (`spdcumulative`; pooled proportion of trials committed at or
  below each SPD):

| SPD at or below | Easy | Ambiguous | Misleading |
| :--- | ---: | ---: | ---: |
| 0.40 | 0.008 | 0.058 | 0.059 |
| 0.60 | 0.022 | 0.253 | 0.241 |
| 0.80 | 0.427 | 0.806 | **0.875** |

  Ambiguous and misleading agree closely at the low thresholds and separate at
  0.80, where misleading is the most tightly concentrated of the three: 87% of
  those commitments are made at or below 0.80 SPD.
- Easy vs. either harder class is about as large an effect as behavioral data
  gets (dz ≈ 3, near-zero group overlap).
- **Ambiguous vs. misleading is small and stated as a bound, not an
  absence.** The paired difference is +0.016 SPD, p = .074; its 90% CI is
  [+0.001, +0.031] SPD (`groupstats`, `ci_low`/`ci_high`), so at the 90% level
  ambiguous commitments sit slightly higher.
- Read directly: **the data rule out any difference larger than 0.0315 SPD
  (dz = 0.627); a smaller one remains possible and this sample cannot exclude
  it.** That is `groupstats`'s `equivalence_bound`/`equivalence_bound_dz`: the
  smallest bound a two-one-sided-tests check passes at α = .05, which is the
  90% interval's furthest endpoint. It is reported as one number rather than
  as a list of candidate bounds that do and do not pass.

**Interpretation.**

- **A partial dissociation from the decision-time result above.** In *time*,
  ambiguous and misleading differ reliably (misleading faster through the
  fast/typical range; dz = 0.95). In *confidence-at-commitment* the difference
  is about 0.016 SPD and does not reach p < .05, though the equivalence bound
  (dz = 0.63) does not exclude a medium effect — subjects commit to both hard
  classes at SPD ≈ 0.65, despite reaching that point at different speeds.
- Time-to-decide and quality-of-decision are not the same knob here: the
  ambiguous-vs-misleading timing difference is large and reliable, while any
  confidence difference is small.
- **Not a fixed evidence threshold.** A single fixed confidence criterion
  would put SPD-at-decision in roughly the same place for every class — the
  threshold doesn't know how the evidence got there. Instead easy resolves at
  0.79 against 0.65–0.66 for both hard classes.
- **That fits urgency gating.** Easy trials reach high confidence fast,
  clearing a high bar before urgency would ever force the issue; hard trials
  take longer to reach any given confidence level, so a rising urgency signal
  cuts them off lower — regardless of whether stronger evidence might
  eventually have arrived.
- A third independent line pointing at the same mechanism as H1 (model
  comparison) and the Fast/Slow proportional stretch — this time from
  confidence-at-commitment rather than timing.

Figure: `spdcumulative-class` (F08). The class contrasts above are quoted, not drawn.

### The declining evidence criterion is an artifact of the evidence scale

**Result.**

- The criterion is how much evidence favouring the chosen target a subject held
  at the moment of commitment. A criterion that *falls* with decision time —
  settling for weaker support the longer a trial runs — is the classic
  behavioral signature of urgency gating, and is what the first-order measure
  reports here.
- Two scorings of "evidence" are available. On the same 16,181 trials, the same
  32 subjects and the same regression, they disagree in sign
  (`criterionscale`, `criterionscalestats`):

| Evidence scale | Slope (per s) | 95% CI | t(31) | p | dz |
| :--- | ---: | :--- | ---: | ---: | ---: |
| First-order SumLogLR | **−0.081** | [−0.136, −0.026] | −3.02 | .0050 | −0.53 |
| Exact posterior (log odds) | **+0.385** | [+0.294, +0.477] | 8.56 | 1.1e-9 | 1.51 |

- The contrast is paired within subject: **Δ = −0.466 per s**, t(31) = −12.47,
  p = 1.3e-13, dz = −2.20. The two measures nonetheless correlate across
  subjects (r = 0.56, p = 9.1e-4) — subjects rank similarly on both while
  the population sign is opposite, which is what a systematic change of scale
  looks like and what noise or an outlying subgroup does not.
- **The reversal follows from the finite horizon.** SumLogLR is the
  chosen-target token lead times `log(0.604736 / 0.395264)`, so it cannot see
  how many tokens remain. The trial always ends at 15, so the same lead means
  progressively more:

| A lead of 3 | Exact P(win) | First-order SumLogLR |
| :--- | ---: | ---: |
| after token 5 (10 remain) | 0.83 | 1.276 |
| after token 11 (4 remain) | 0.94 | 1.276 |
| after token 13 (2 remain) | **1.00** | 1.276 |

  An observer without noise who commits exactly at one *unchanging*
  posterior threshold must therefore accept a smaller and smaller token lead
  as the chance to overturn it disappears: measured in SumLogLR, that
  observer's criterion declines while the policy never moves. The fitted
  models do not behave like that observer. Simulated from each subject's own
  fits (10 decisions per real trial; `scripts/ssm_predictive_checks.py`,
  `predictive_criterion`), the model that commits at a fixed chance of
  winning, with its noise and 200-ms filter, holds a token lead at commitment
  that *rises* with decision time (+0.075 per s, 95% CI +0.047 to +0.102).
  Only the models whose threshold falls with time produce a falling token
  lead (multiplicative urgency −0.138 per s, collapsing threshold −0.046 per
  s), and none reproduces both observed slopes.
- **Neither scale identifies the true sign.** The first-order scale is
  confounded by the horizon. The exact posterior is read off the design's
  success-probability grid, which coarsens sharply late in a trial, so part of
  the positive slope is discretization rather than a rising criterion. The two
  are contaminated in opposite directions, and this diagnostic cannot
  adjudicate between them.
- **Neither scale shows a Fast/Slow difference, and both nulls are reported as
  bounds.** First-order Fast − Slow = +0.004, 90% CI [−0.046, +0.053]; exact
  −0.087, 90% CI [−0.208, +0.034]. The first-order bound is 0.66× the pooled
  slope it is measured against: this test could have missed a condition
  difference about two thirds the size of the entire effect, so `p = .90` is
  close to uninformative. Quote the bounds.
- **The profile is not a straight line.** Each subject's binned profile is
  projected onto the orthogonal polynomials above the line and tested with
  Hotelling's T² (`criterionscalestats`, term `nonlinearity_omnibus`), with
  each subject's quadratic coefficient as the curvature
  (`curvature_per_s_squared`). Both profiles depart from a line (first-order
  T² = 110.0, F(8, 20) = 10.19, p = 1.4e-5; exact T² = 78.9, F(8, 20) = 7.31,
  p = 1.5e-4, 28 subjects), without a reliable quadratic bend on either scale
  (curvature p = .19 and .41). The fitted slope is a summary, not
  a claim that the criterion moves by the same amount at every token.

**Method.**

- Both scales are fitted on one trial set, which is what makes the difference
  between them attributable to the scale rather than to the sample: trials
  whose token log aligns with the design (`design_time_alignment_valid`)
  with a commitment after the first token. A pre-first-token commitment has no
  sensory evidence to score.
- Trial-level OLS per subject against decision time in seconds. The raw success
  probability is deliberately not fitted: it is bounded at 1 and compresses
  exactly where late commitments sit, which flattens the contrast instead of
  testing it. Both reported scales are log-odds, so their slopes are
  comparable.
- Binning is 200 ms. Panels A and B draw every bin held by at least half the
  cohort; the linearity omnibus requires 90%. The two rules differ on purpose:
  the omnibus needs a complete profile from every subject it tests, and the
  display rule would have kept 14 bins but only 10 of 32
  subjects — those with unusually wide decision-time distributions. The
  stricter rule tested ten bins spanning 0.5–2.3 s, holding 92% of trials, on
  28 subjects.

**Interpretation.**

- **A declining first-order criterion is not by itself evidence of urgency on
  this task.** Any fixed-horizon token design will produce one whether or not
  the decision policy changes, so the measure cannot distinguish a falling
  threshold from an unchanging one. This is a general caution for replications of
  Cisek et al. (2009), not a peculiarity of this dataset.
- **The urgency account is unaffected.** It rests on the sequential-sampling
  comparison — urgency gating beats fixed-threshold integration by ΔBIC −239.6
  (t(31) = −7.99, p = 5.0e-9, 30/32 subjects), confirmed out of sample. What is
  withdrawn is the claim that a model-free measure independently corroborates
  it; the model comparison never depended on this figure.
- A model-free criterion plot is interpretable only once the evidence scale
  accounts for the evidence still to come. Neither scale available here does
  so cleanly, which is the honest limit of the diagnostic.

Figure: `criterionscale-comparison` (F09) — A and B are the same trials and the
same subjects, scored two ways, so the reversal between them is attributable to
the scale alone; C shows it holding within subject rather than only in the group
mean. The figure carries no colour scope: black is the observed series and grey
the derived one in every panel. The slope tests, the Fast − Slow bounds and the
between-scale correlation are quoted, not drawn; C keeps the Δ bracket.

### The conditional accuracy function measures trial composition, not a speed–accuracy trade-off

**Result.**

- Pooled over classes, accuracy falls steadily across within-subject
  decision-time quintiles (`conditionalaccuracy`,
  `conditionalaccuracystats`, n = 32, ~102 trials per subject per bin):

| Quintile | Bin mean DT | Accuracy | 95% CI |
| :--- | ---: | ---: | :--- |
| 1 | 678 ms | 0.897 | [0.880, 0.914] |
| 2 | 964 ms | 0.872 | [0.857, 0.887] |
| 3 | 1183 ms | 0.843 | [0.826, 0.861] |
| 4 | 1444 ms | 0.798 | [0.775, 0.822] |
| 5 | 1949 ms | 0.777 | [0.758, 0.795] |

- The trend is **−0.0314 accuracy per quintile**, 95% CI [−0.0372, −0.0255],
  t(31) = −10.92, p = 3.8e-12 — equivalently **−0.112 per second** of the
  drawn axis, [−0.136, −0.088], t(31) = −9.53, p = 9.9e-11. Both units are
  registered (`accuracy_slope_per_bin`, `accuracy_slope_per_second`); the
  figure annotates the per-second one because its x-axis is time.
- **Resolved by trial class the function does not survive.** The same bins,
  the same subjects, split by what the trials actually are:

| Class | Bin 1 → bin 5 accuracy | Slope per quintile | 95% CI | p |
| :--- | :--- | ---: | :--- | ---: |
| easy | 0.996 → 0.900 | −0.0203 | [−0.0290, −0.0116] | 4.3e-5 |
| ambiguous | 0.726 → 0.772 | +0.0013 | [−0.0180, +0.0207] | .89 |
| misleading | **0.085 → 0.599** | **+0.1288** | [+0.1104, +0.1471] | 3.4e-15 |
| unclassified | 0.963 → 0.807 | −0.0391 | [−0.0474, −0.0309] | 7.1e-11 |

- **The one class whose early evidence actively misleads runs the other way,
  and by far the largest amount.** Misleading trials start at 8.5% correct —
  reliably *below* chance, t(31) = −21.88, p = 2.1e-20, which is what
  `SP3 < 0.40` demands — and end at 59.9%, reliably *above* it,
  t(31) = 3.62, p = .0010. Accuracy on these trials is a direct function of
  how long the subject waited, and the crossing of chance is the effect.
- **The ambiguous null is stated as a bound.** Its slope excludes any effect
  larger than **0.0174 accuracy per quintile** (`equivalence_bound`, the
  furthest endpoint of the 90% interval), against a pooled slope of 0.0314.
  Restricting to bins holding at least five ambiguous trials — a sensitivity
  check, since dropping thin cells selects on the axis under test — gives
  −0.0087, 95% CI [−0.0237, +0.0063], p = .25. Flat either way.
- **The pooled decline is composition.** Which trials occupy a bin changes
  drastically across the function (`class_proportion_first_to_last`,
  bin 1 → bin 5):

| Class | Share of bin 1 | Share of bin 5 | Δ | p |
| :--- | ---: | ---: | ---: | ---: |
| easy | 43.2% | 10.4% | −0.328 | 9.8e-18 |
| ambiguous | 7.6% | 34.1% | +0.264 | 1.4e-17 |
| misleading | 7.2% | 14.7% | +0.075 | 1.6e-8 |
| unclassified | 42.0% | 40.8% | −0.012 | .52 |

  The fastest bin is nearly half easy trials, which are at ceiling; the
  slowest is a third ambiguous, which are not. Removing each subject's
  per-class mean and adding back their grand mean — the same adjustment F04's
  panel B uses — cuts the slope from **−0.0314 to −0.0067 per quintile**,
  95% CI [−0.0109, −0.0024], t(31) = −3.18, p = .0033. **Composition accounts
  for 79% of it.**
- **Attributed by class, the same split says which stratum carries what**
  (`accuracy_change_decomposition`). Each subject's first-to-last change
  (−0.1201) splits exactly into a composition part and a within-class part —
  for one class, `p₅a₅ − p₁a₁ ≡ Δp·ā + p̄·Δa` — so the two terms sum to that
  subject's own observed change with no residual:

| | Composition | Within class |
| :--- | ---: | ---: |
| easy | −0.3096 | −0.0278 |
| ambiguous | +0.1973 | +0.0097 (n.s.) |
| misleading | +0.0277 | **+0.0558** |
| unclassified | −0.0091 (n.s.) | **−0.0641** |
| **total** | **−0.0937**, 78.1% | **−0.0263** |

- **The second route agrees, but not to the precision the two numbers
  suggest.** The composition share of the endpoint change is **78.1%** and the
  share of the slope removed by the class adjustment is **78.8%** — different
  quantities on different supports, one splitting two bins and the other
  fitting five. Both are ratios of subject means, so neither has a per-subject
  value to average (one subject's own accuracy change is positive, and their
  share is unbounded); the comparison is a paired bootstrap over subjects
  instead, 20,000 resamples, both routes driven by the same resample
  (`composition_share_agreement`). The routes differ by **−0.007**, 95% CI
  [−0.155, +0.165], p = .89, and the same test in per-second slope units gives
  −0.008. So the two routes are not distinguishable — but the comparison
  excludes only differences larger than **0.135**, and each route's own
  interval is wide (endpoint [0.61, 1.00], slope [0.70, 0.90]). Agreement to
  0.7 of a percentage point is finer than anything here can resolve and should
  not be read as the routes corroborating each other to the decimal. What is
  supported is the claim actually made: most of the pooled decline is
  composition, by either construction.
- **The within-class part is carried entirely by `unclassified`.** The three
  designed classes' within-class terms sum to **+0.0377**, 95% CI
  [+0.0156, +0.0599], t(31) = 3.48, p = .0015 — reliably *positive*. Holding
  the mixture constant, then, accuracy among the named classes **rises** with
  decision time, and the whole of the residual decline comes from
  `unclassified`. (This is a statement about the within-class term, not about
  what a three-class figure would draw: such a figure would still fall, at
  −0.027 per quintile, because easy → ambiguous mixing still drives it down.)
- **That is why the figure draws four strata and not three.** Each bin is a
  mixture, and the pooled line is the class lines weighted by their share of
  that bin — arithmetic, not interpretation. The four strata reproduce it
  (0.896 / 0.873 / 0.841 / 0.794 / 0.774 against an observed 0.897 / 0.872 /
  0.843 / 0.798 / 0.777); three cannot, because `unclassified` is 41–45% of
  the weight in every bin. A figure claiming the pooled decline *is* the class
  lines plus their mixing cannot demonstrate that while omitting the largest
  class. `unclassified` also contributes almost nothing to the composition
  term — its share of a bin is flat — so it is in the figure for the residual,
  not for the mixture.
- **The residual is real but is an upper bound, not an estimate.** The
  adjustment removes *between*-class composition only, and `unclassified` is a
  residual category rather than a designed one: evidence strength varies
  inside it, so part of its −0.0641 is composition the adjustment cannot see.
  The analysis behind F11 measures that directly
  (`continuousevidencestats`, term `evidence_contrast_within_class`): within
  `unclassified`, accuracy rises **+0.110** between the two early-evidence
  levels it spans, against +0.011 within easy and nothing within ambiguous.
  F11's panels draw only the three designed classes, so this number is quoted
  from the derivative rather than read off that figure. So −0.0067 per quintile bounds any
  genuine accuracy-versus-time relation from above rather than estimating one.
- The endpoint form of that residual is weaker than the slope form: the
  within-class term above is −0.0263, 95% CI [−0.0539, +0.0012], p = .060.
  The slope is the better-powered statement — it uses all five bins, the
  endpoint change uses two — and it is the one quoted. Both describe the same
  residual, as F04's panel-B note describes for its own two measures.
- **Neither the pooled nor the adjusted slope differs Fast vs. Slow, and here
  the null is tight.** Pooled Δ = +0.0005 per quintile, 90% CI
  [−0.0048, +0.0057]; class-adjusted Δ = +0.0017, [−0.0026, +0.0059]. The
  bound is 0.18× the pooled slope it is measured against, so unlike F09's
  condition null this one genuinely excludes a difference of consequence.

**Interpretation.**

- **A falling conditional accuracy function is not evidence about the decision
  policy on this design.** It is what a stimulus schedule that front-loads easy
  trials and back-loads ambiguous ones produces regardless of policy. The
  earlier reading of this figure — that slow decisions are not more accurate —
  quoted the pooled slope as if the bins held comparable trials, and they do
  not.
- **Read by class, the sign is set by the evidence, not by the clock.** Where
  early evidence points the right way (easy) accuracy is at ceiling and can
  only fall; where it points the wrong way (misleading) waiting is what
  recovers the correct answer, and accuracy climbs from below chance to above
  it. Where it points nowhere (ambiguous) time buys nothing, bounded at
  0.017 per quintile. That is three different relations between time and
  accuracy in one dataset, and the pooled curve shows none of them.
- **The misleading trajectory is the informative one for the urgency account.**
  It says the accumulated evidence really does keep improving on these trials,
  so a subject who commits early on them is not failing to extract information
  that is there — they are committing before it arrives. That is a cost of a
  time-dependent commitment policy, and it is measured here rather than
  assumed. It is not by itself evidence *for* urgency gating: a fixed threshold
  reached at different times would also produce it. The mechanistic
  adjudication is F13–F14.
- The tight Fast/Slow null adds a small constraint on that adjudication: the
  urgency manipulation moves *when* subjects commit (F06, +11%) without
  measurably changing how accuracy relates to commitment time.

Figure: `conditionalaccuracy-caf` (F10) — A is the four strata against the same
bins with chance drawn in; B is the pooled function against its class-adjusted
counterpart, the same construction as F04's panel B, so the gap between the two
lines *is* the compositional part. The slopes (per second, because the axis
is time) and the ambiguous slope's equivalence bound are quoted above, not
drawn; the per-quintile values are registered alongside them. F10-F12 and the
report composite F23 share their panel functions.

### Early evidence constrains the trial but does not determine it — and it is not a continuous predictor

**Result.**

- Early evidence is the design's success probability after **3 of 15 tokens** —
  the earliest point the classification rule uses (`SP3 < 0.40` defines
  misleading) and one where 71.4% of trials are still running, against 45.0%
  by jump 5 and 16.6% by jump 8.
- **Three tokens admit exactly four splits, so the predictor has exactly four
  values**: 0.194, 0.387, 0.613, 0.806. `sum_log_lr_design_early` is exactly
  `logit(sp_design_early)`, so it has the same four. Nothing about it is
  continuous. The per-unit coefficients in `continuousevidence` are contrasts
  between levels — the decision-time fit sees **2** distinct predictor values
  and the accuracy fit **4** (`n_predictor_levels`) — and the registered
  −270.0 ms per unit is arithmetically identical to each subject's difference
  of two means over the gap between them. Quote
  `evidence_contrast_within_class`, in milliseconds, instead.
- **Each class occupies exactly two adjacent levels, forced by the
  classification rule**, so no series spans the axis and the gaps are a
  property of the stimulus set rather than missing data:

| Level | easy | ambiguous | misleading | unclassified |
| :--- | ---: | ---: | ---: | ---: |
| 0.194 (lead −3) | – | – | 12 | – |
| 0.387 (lead −1) | – | 641 | 1,706 | – |
| 0.613 (lead +1) | 2,179 | 2,842 | – | 6,175 |
| 0.806 (lead +3) | 1,919 | – | – | 850 |

  Ambiguous requires `SP2 = 0.50`, so its first two tokens split 1-1 and the
  third can only make the lead ±1. Easy requires `SP2 > 0.60`, so its lead is
  +1 or +3. Misleading is *defined* by `SP3 < 0.40` — the plotted variable is
  in its own rule — so its lead is negative. No random sequence leaves the
  correct target trailing after three tokens, so unclassified is
  positive-only. The 0-3 level holds 12 trials in the whole dataset and is
  drawn anyway, with its count on the axis.
- **At a fixed level, class still decides the trial** — the figure's result,
  and a within-subject comparison in both clusters that hold one
  (`class_contrast_at_level`, n = 32):

| Level | Contrast | Δ decision time | Δ accuracy |
| :--- | :--- | ---: | ---: |
| 0.61 | ambiguous − easy | **+350.5 ms**, dz = 2.80 | **−0.207**, dz = −3.11 |
| 0.39 | ambiguous − misleading | +78.5 ms, p = .0018 | **+0.372**, dz = 2.50 |

- The 0.39 pair is the sharpest test: those trials share the
  success-probability profile through the first eight tokens and separate only
  at `SP11` (see "Trial-classification reference frame"). Their timing barely
  differs while their accuracy differs by 0.372 — 0.749 against 0.377, either
  side of chance.
- **Holding class fixed, the early read moves behaviour in some classes and
  not others** (`evidence_contrast_within_class`; misleading has one testable
  level and so no contrast):

| Class | Levels | Δ decision time | Δ accuracy |
| :--- | :--- | ---: | ---: |
| easy | 0.61 → 0.81 | −105.9 ms, t(31) = −7.57 | +0.011, p = .034 |
| ambiguous | 0.39 → 0.61 | −3.8 ms, \|Δ\| < 35.6 ms | +0.027, \|Δ\| < 0.094 |

  `unclassified`, which the figure does not draw, gives −119.7 ms and
  **+0.110** accuracy over 0.61 → 0.81; that accuracy effect is what F10 cites
  when it calls its class-adjusted residual an upper bound.
- **Neither coefficient differs Fast vs. Slow, and both nulls are bounded.**
  Decision-time slope Δ = +1.5 ms per unit, excluding anything above 27.5
  against a slope of 270; accuracy slope Δ = −0.064, bound 0.238 against 2.39.

**Token order: a confound that runs the wrong way**
(`continuousevidenceorder`, `continuousevidencestats`).

- "The same early evidence" holds for the *strength* after three tokens, not
  for the sequence. A 2-1 lead is reachable three ways, and at SP = 0.61 the
  classes hold disjoint sets of them (`order_composition`): **every** easy
  trial is correct-correct-wrong, and **no** ambiguous trial is (71.3%
  correct-wrong-correct, 28.7% wrong-correct-correct). Given the primacy
  kernel, those are not the same evidence to a subject.
- The order effect is real and sizeable. Holding class *and* level fixed and
  contrasting a correct first jump against a wrong one
  (`first_token_contrast`), a correct first jump makes the decision
  **slower**: +82.7 ms within ambiguous at 0.61 (t(31) = 4.66, p = .0001) and
  +109.5 ms within unclassified at the same level (t(31) = 4.48, p = .0001).
- **It therefore suppresses the reported gaps rather than creating them.** Easy
  is the all-correct-first group and should be ~80–110 ms *slower* on order
  alone, yet it is 350 ms faster than ambiguous. The class contrasts above are
  floors, not inflated estimates.

**Interpretation.**

- **This figure does not license a "continuous evidence" claim.** A
  four-level factor fitted with OLS
  returns a slope, but there is no linearity to test and no shape to see.
- **It also cannot corroborate the class analysis, because it is largely a
  recoding of it.** All 1,718 misleading trials sit below chance and no easy or
  unclassified trial does; the 0.81 level holds only easy and unclassified
  trials; and the cut itself is the one the classification rule reads. That
  the two analyses "agree, so the three-class reduction is not creating the DT
  effect" therefore carries much less than it appears to — they are largely
  the same variable.
- **What it establishes is the size of what early evidence leaves open.** Three
  tokens fix a great deal — accuracy runs 0.38 to 0.99 across the levels — and
  still leave 350 ms of decision time and 0.21 of accuracy to be settled by
  the tokens that follow. Subjects track the sequence rather than committing to
  the early read.
- **That is the measurement F10's residual needed.** F10 removes between-class
  composition and leaves −0.0067 per quintile, reported as an upper bound
  because evidence strength still varies *within* a class. Here that variation
  is measured: real in easy and unclassified, absent in ambiguous.

Figure: `continuousevidence-effects` (F11) — A and B are **clustered by
evidence level**, one marker per class within each cluster, chance drawn on B,
and the x axis gives only the chance of winning after 3 tokens (the token lead
and trial count per level are in `continuousevidenceprofile`).
The encoding follows the claim: the comparison is *within* a level, so it is
the vertical spread inside a cluster rather than a gap between the ends of two
lines. Error bars are within-subject across the classes in a cluster, which is
the contrast each marker reports; the faint connectors carry the weaker
across-level claim. Only the three designed classes are drawn. The key and the
derivative names still say "continuous": keys are the durable reference, and
derivative names follow the key rather than the claim.

### The choice kernel shows primacy; Fast weights jumps 1–6 above Slow, and only jump 5 survives correction

**Result.**

- Per-subject logistic weights for each of the first eight token jumps, with
  tokens after commitment coded as unseen (`reversecorrelation`,
  `reversecorrelationstats`, n = 32). Each subject and condition is fitted by
  logistic regression with Firth's penalty
  (`meg_tokens.behavior.math.regression.firth_logistic`; Firth 1993, Heinze
  and Schemper 2002). Six subjects (H01, H03, H15, H20, H26, H29) have choices
  fully determined by the jump directions on part of the trials in Fast or in
  Slow, where maximum likelihood does not converge; the penalty keeps their
  weights finite, so all 32 subjects enter every condition.
- **Every jump carries weight**: 8 of 8 depart from zero at the corrected
  threshold in each condition (`all_jumps_vs_zero`; largest p = 1.2e-7 pooled).
- **The kernel shows clear primacy**, falling across the window to less than
  half its first value:

| Jump | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Weight | 2.55 | 2.26 | 2.27 | 1.96 | 1.66 | 1.65 | 1.49 | 1.13 |

- **Fast weights the first six jumps above Slow.** The Fast-minus-Slow
  difference is positive at jumps 1–6 (+0.28 to +0.63). At Bonferroni
  α = .00625 for the eight jumps it survives at **jump 5 only** (p = .0012);
  jumps 1, 3, 4 and 6 have p between .011 and .029 uncorrected, jump 2
  p = .066.
- **Where the conditions become equal is not established.** Jump 6 Δ = +0.55
  excludes only differences above 0.94, jump 7 Δ = −0.25 excludes above 0.72,
  jump 8 Δ = +0.16 excludes above 0.52, against a jump-8 weight of 1.13.
- Restricted to the 26 subjects that maximum likelihood fits in both
  conditions, the same Firth estimates give a Fast-minus-Slow difference that
  survives correction at jumps 1–4. Among the six added subjects, H01, H03 and
  H20 weight jumps 1–4 more in Fast, as the 26 do on average, and H15 is
  mixed; H26 weights jumps 1–4 more in Slow (by 1.3–2.3) and H29 jumps 2–3
  (by 2.9–3.1). These two widen the intervals at the early jumps.

**Interpretation.**

- The falling kernel is the solid result: the weight on the eighth jump is
  less than half that on the first. It cannot be read as early tokens
  counting more. Behaviour simulated from every fitted model, the DDM
  included, gives a falling kernel when scored with this same analysis
  (`scripts/ssm_predictive_checks.py`, `predictive_kernel.tsv`), although each
  model weights every token equally: a self-timed stop makes late jumps less
  often seen and less often decisive. The kernel is therefore not specific to
  any of the models.
- The condition effect should be stated as "Fast puts more weight than Slow
  on the first six jumps", with jump 5 the only jump that survives correction.
  Where the difference vanishes is not identified by this analysis.

Figure: `reversecorrelation-kernel` (F12) — A is the kernel with within-subject
intervals, B the Fast-minus-Slow difference at each jump with 95% intervals on
the paired difference. A marker (*) flags each jump below the Bonferroni
threshold for the eight jumps (p < .05/8), stated in the caption rather than
on the panel. Per-subject traces are not drawn: one subject
reaches −3 while the group lines sit between 1.1 and 2.8, so the traces set
the y-range and flatten the three series they exist to contextualise.

### Urgency gating beats fixed-threshold integration, and beats a collapsing threshold — but the mechanism is not thereby identified

**Result.**

- Fourteen sequential-sampling models are fitted to the same
  `primary_analysis_eligible` trials, with the same observation model and
  validation folds. Eight take the token lead as their evidence: a
  fixed-threshold integrator (`ddm`), a hyperbolically collapsing threshold
  (`collapsing`), filtered evidence against a fixed threshold
  (`filtered_fixed`), the 2012 urgency-gating reproduction (`urgency`),
  urgency gating with a fitted filter time constant (`urgency_free_tau`),
  filtered evidence with additive urgency (`additive_urgency`), and `ddm` and
  `urgency` with trial-to-trial variability in starting point and extra delay
  (`ddm_variability`, `urgency_variability`). Six repeat the first six with
  the log odds that the correct target wins as the evidence (`*_logodds`).
  Specification, shared conventions, and why each is included: "Model
  specification," below. The token-lead fits are seeded and reproduce the
  eight-model run exactly.
- **In sample**, ΔBIC against the integrator (negative favours the candidate;
  `ssmcomparisonstats`, `condition = all`, n = 32):

| Model | ΔBIC vs. `ddm` | t(31) | p | subjects favouring |
| :--- | ---: | ---: | ---: | ---: |
| `urgency_free_tau` | **−252.9** | −7.97 | 5.3e-9 | 30/32 |
| `urgency` | **−239.6** | −7.99 | 5.0e-9 | 30/32 |
| `additive_urgency` | **−232.7** | −8.80 | 6.1e-10 | 31/32 |
| `urgency_variability` | **−227.4** | −7.56 | 1.6e-8 | 30/32 |
| `collapsing` | **−170.2** | −10.27 | 1.7e-11 | 31/32 |
| `ddm_variability` | +11.1 | 9.18 | 2.4e-10 | 2/32 |
| `filtered_fixed` | +85.5 | 11.64 | 7.6e-13 | 1/32 |
| `urgency_free_tau_logodds` | −210.7 | −6.83 | 1.2e-7 | 29/32 |
| `urgency_logodds` | −207.1 | −6.76 | 1.4e-7 | 29/32 |
| `additive_urgency_logodds` | −197.9 | −7.26 | 3.6e-8 | 29/32 |
| `collapsing_logodds` | −162.9 | −8.13 | 3.5e-9 | 29/32 |
| `ddm_logodds` | −14.8 | −2.14 | .040 | 18/32 |
| `filtered_fixed_logodds` | +64.3 | 7.57 | 1.6e-8 | 6/32 |

- **Out of sample**, three-fold held-out log-likelihood per trial (positive
  favours the candidate; `ssmheldout`, `ssmheldoutstats`):

| Model | Δ per-trial LL vs. `ddm` | 95% CI | p | subjects favouring |
| :--- | ---: | :--- | ---: | ---: |
| `urgency_free_tau` | **+0.261** | [+0.194, +0.327] | 5.2e-9 | 30/32 |
| `urgency` | **+0.245** | [+0.182, +0.308] | 5.8e-9 | 30/32 |
| `urgency_variability` | **+0.245** | [+0.181, +0.308] | 7.2e-9 | 30/32 |
| `additive_urgency` | **+0.237** | [+0.181, +0.294] | 1.1e-9 | 31/32 |
| `collapsing` | **+0.176** | [+0.140, +0.211] | 3.1e-11 | 31/32 |
| `ddm_variability` | −0.003 | [−0.011, +0.004] | .36 | 9/32 |
| `filtered_fixed` | −0.096 | [−0.116, −0.076] | 4.4e-11 | 1/32 |
| `urgency_free_tau_logodds` | +0.215 | [+0.152, +0.278] | 8.8e-8 | 29/32 |
| `urgency_logodds` | +0.211 | [+0.148, +0.275] | 1.3e-7 | 29/32 |
| `additive_urgency_logodds` | +0.199 | [+0.141, +0.256] | 6.1e-8 | 29/32 |
| `collapsing_logodds` | +0.167 | [+0.124, +0.209] | 4.5e-9 | 29/32 |
| `ddm_logodds` | +0.014 | [−0.001, +0.028] | .061 | 19/32 |
| `filtered_fixed_logodds` | −0.070 | [−0.089, −0.052] | 1.1e-8 | 4/32 |

- **The evidence is the token lead, under urgency.** Each model's token-lead
  version against its log-odds version, held out (`ssmheldoutpairwise`,
  positive favours the token lead): `urgency` +0.034 [+0.024, +0.044],
  p = 4.5e-8, `urgency_free_tau` +0.045 [+0.033, +0.058], p = 1.3e-8, and
  `additive_urgency` +0.039 [+0.028, +0.050], p = 5.5e-8, each in 32 of 32
  subjects. Without urgency the evidence scale is not settled: `collapsing`
  +0.009 (p = .053, 20 of 32), `ddm` −0.014 (p = .061, 13 of 32) and
  `filtered_fixed` −0.026 (p = .020, 12 of 32).

- The time-dependent accounts are therefore all real, and **the direct
  contrast separates urgency from the collapsing threshold**: urgency beats it
  out of sample by +0.070 per-trial log-likelihood, 95% CI [+0.040, +0.099],
  t(31) = 4.76, p = 4.3e-5, in 28 of 32 subjects (`ssmheldoutpairwise`). This
  is the comparison that matters, because a collapsing threshold can mimic a
  declining behavioral criterion just as well as urgency gating can.
- **Among the urgency models the differences are small**
  (`ssmheldoutpairwise`, `condition = all`, per-trial held-out
  log-likelihood, positive favours the first model):

| Contrast | Δ per-trial LL | 95% CI | t(31) | p | dz | subjects favouring |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| urgency − collapsing | **+0.070** | [+0.040, +0.099] | 4.76 | 4.3e-5 | 0.84 | 28/32 |
| additive − collapsing | **+0.062** | [+0.036, +0.088] | 4.87 | 3.1e-5 | 0.86 | 26/32 |
| urgency − additive | +0.008 | [−0.009, +0.025] | 0.94 | .35 | 0.17 | 24/32 |
| `urgency_free_tau` − urgency | **+0.015** | [+0.009, +0.022] | 4.73 | 4.6e-5 | 0.84 | 24/32 |
| `urgency_free_tau` − additive | +0.023 | [+0.006, +0.040] | 2.75 | .0098 | 0.49 | 28/32 |
| `urgency_variability` − urgency | −0.0003 | [−0.0017, +0.0010] | −0.54 | .59 | −0.10 | 16/32 |
| `ddm_variability` − `ddm` | −0.003 | [−0.011, +0.004] | −0.94 | .36 | −0.17 | 9/32 |

  The pairwise means are exactly additive (urgency − collapsing plus
  collapsing − `ddm` equals urgency − `ddm`, to the last digit), so they are
  arithmetic on the candidate-versus-`ddm` means above. Their intervals and
  p-values are separately estimated and so are not redundant as tests, but
  they are not independent evidence: fourteen models yield thirteen
  independent held-out differences, not the 91 pairs in the table.
- **These margins are group effects, not per-subject constants.** The
  urgency-minus-collapsing difference ranges from −0.170 to +0.201 across
  subjects, and absolute held-out fit varies about seven-fold (−1.288 to
  −0.193 per trial for `urgency`). The ordering is consistent — 26 to 31 of 32
  subjects in every contrast against `ddm` or `collapsing` — but no individual
  subject's margin is a measurement, for the same reason the fitted urgency
  parameters are not (below).
- **Additive against multiplicative urgency.** `additive_urgency` and
  `urgency` share the filtered evidence and differ only in how urgency
  combines with it: added, a threshold falling linearly with time;
  multiplied, a threshold falling as `1 / (t + onset)`. Their held-out
  contrast is the test between the two (see "Model specification"), and it
  does not separate them: +0.008 per trial, p = .35.
- **Trial-to-trial variability adds nothing.** `ddm_variability` and
  `urgency_variability` fit no better than the models they extend, held out
  (p = .36 and .59) or in sample (`ddm_variability` ΔBIC +11.1 against `ddm`;
  `urgency_variability` −227.4 against `urgency`'s −239.6).
- **Model selection and parameter recovery are tested in the region the fits
  actually occupy** (F15; `ssmparameterrecoverystats`, `ssmmodelrecoverystats`).
  Truths are drawn from the accepted condition-specific fits, at the
  production estimator's three starts, and each synthetic dataset is the
  source cell's own design: one simulated decision per real trial, on that
  trial's token path, under the 8 s fit horizon. A truth with a parameter at
  a nested limit (`collapse_rate`, `additive_scale`, `start_fraction` or
  `nondecision_spread_s` at 0, `filter_tau_s` at its upper limit) generates
  data from a simpler model in the set, so the recovery tables are reported
  for all truths and again without those (`truth_subset`). Model selection is
  by BIC and by AIC (`criterion`); the main comparison itself uses held-out
  scores.

  By BIC the correct model wins in **108 of 168** cases (12 simulated
  datasets per model, all fourteen fitted to each). `collapsing`,
  `filtered_fixed` and `ddm_logodds` are recovered in 12 of 12; `ddm`,
  `urgency`, `collapsing_logodds` and `filtered_fixed_logodds` in 11 of 12;
  `urgency_logodds` and `additive_urgency_logodds` in 8 of 12;
  `additive_urgency` in 5 of 12 (5 select `additive_urgency_logodds`, 2
  `urgency`); `urgency_free_tau` in 4 of 12 (3 select `urgency`, 2
  `additive_urgency`) and `urgency_free_tau_logodds` in 3 of 12. Most misses
  stay within the urgency family or swap the evidence scale. **The two
  variability models are never recovered**: all 12 `ddm_variability` datasets
  select `ddm`, and the 12 `urgency_variability` datasets select `urgency`
  (8), `additive_urgency` (2) or `urgency_logodds` (2). Leaving out the truths
  at a nested limit (10 of the 12 `ddm_variability` truths, 5 of the 12
  `urgency_variability` truths) does not change this: 0 of 2 and 0 of 7. AIC
  recovers the correct model in 104 of 168, and the variability models still
  almost never (1 of 12, 0 of 12). Margins are small: the median BIC
  difference between the best and second-best fitted model of a simulated
  dataset is 4.1 points, and 157 of 168 are decided by under 10 points
  (`ssmmodelrecovery`).

  The urgency parameters recover well:

| parameter | r | 95% CI |
| :--- | ---: | :--- |
| `urgency_scale` | **0.928** | [+0.76, +0.98] |
| `urgency_onset_s` | **0.911** | [+0.71, +0.97] |
| `additive_scale` | **0.967** | [+0.88, +0.99] |
| `drift_scale` (urgency) | 0.990 | [+0.96, +1.00] |
| `filter_tau_s` (`urgency_free_tau`) | 1.000 | [+1.00, +1.00] |

  Truths drawn from the fitted values ask whether the models are separable
  where the fits lie, not anywhere in parameter space. The limits that remain
  (`nondecision_s`, the variability parameters, `boundary_rate`) are under
  "What is identified, and what is not," below.
- **Robustness refits: the ranking does not change** (`ssmrobustness`,
  `ssmrobustnessstats`). The configurations are the baseline refit, a 20 ms
  solver grid (`solver_20ms`), doubled upper limits for urgency scale, urgency
  onset, collapse rate, starting threshold (`bound`), drift scale and leak
  gain (`expanded_bounds`), and
  an extra delay allowed down to −0.3 s (`nondecision_below_zero`). In every
  configuration `urgency_free_tau` has the most negative mean ΔBIC (−251.4 to
  −273.8), the urgency models stay ahead of `collapsing`, and `collapsing`
  stays ahead of `ddm`; each log-odds model stays behind its token-lead
  version under urgency. Subject by subject, the baseline refit's lowest BIC
  among all fourteen is `urgency_free_tau` in 17 subjects, `urgency` in 9,
  `collapsing` in 3, `additive_urgency` in 2 and `filtered_fixed` in 1; no
  log-odds model is lowest for any subject. `expanded_bounds` did not
  change the ranking, although many urgency-scale and onset estimates sat near
  the original upper limit.
- **Non-decision time sits at its lower limit.** In the production fits
  `nondecision_s` is at its lower limit of 0 in 27 to 32 of the 32 pooled
  cells of every model, and in all 32 for the four urgency models and
  `collapsing` (`ssmboundaryaudit`). Decision time is already corrected by each
  subject's simple RT for the responding hand, so `nondecision_s` is the
  residual delay beyond that correction. When it may go below zero
  (`nondecision_below_zero`), the fitted value moves to a median of −0.07 to
  −0.13 s across the twelve main models (−0.17 s for `urgency_variability`),
  and the token-lead time-dependent models' advantage over `ddm` grows by a
  further 21 to 33 BIC points on average (`urgency` and `urgency_variability`
  in 32 of 32 subjects; 9 to 20 points for their log-odds versions); the
  urgency models stay ahead of `collapsing`, and `collapsing` ahead of
  `ddm`.
- **Censoring at the limit attenuates the Fast/Slow urgency contrast rather
  than creating it.** The obvious objection to the `urgency_scale` condition
  contrast is that estimates pinned at the upper limit manufacture it.
  Relaxing the limit makes it **larger**, not smaller: Fast-minus-Slow goes
  from −0.093 (t(31) = −2.18, p = .037) in the baseline refit to −0.195
  (t(31) = −2.77, p = .0095) under `expanded_bounds`, where no cell is censored
  (`ssmrobustnessstats`, `analysis = ssm_robustness_parameter_contrast`). This
  bounds the censoring objection, and the recovery result corroborates it:
  with `urgency_scale` recovering at r = 0.93 in the fitted region, a
  subject's estimate is a measurement of that subject, so the contrast is a
  contrast between measured values.
- **The win over the collapsing threshold does not come from the subjects
  whose fit has no observed-information SE.** The result does not depend on
  which subjects yielded a finite Hessian (`ssmheldoutrobustness`,
  `analysis = ssm_heldout_identifiability_subset`):

| Subset | n | urgency − collapsing | t | p |
| :--- | ---: | ---: | ---: | ---: |
| all subjects | 32 | +0.0695 | 4.76 | 4.3e-5 |
| `urgency_scale` not pinned at its limit | 24 | +0.0660 | 4.01 | .00055 |
| finite observed-information SE | 15 | +0.0589 | 2.66 | .019 |

  Subjects with a pinned estimate and subjects without one show
  indistinguishable advantages (Welch t = −0.38, p = .71), and the effect is
  of similar size in all three subsets.
- **No single subject carries it, and it does not need normality**
  (`analysis = ssm_heldout_influence`). Leave-one-subject-out on
  urgency − collapsing: the least favourable of all 32 deletions still gives
  t = 4.50, p = 9.5e-5. Wilcoxon p = 3.2e-5; sign test p = 1.9e-5. Dropping
  H20 — the subject flagged as influential elsewhere in this write-up — gives
  the most favourable result of the 32 deletions, so removing it strengthens
  rather than weakens the contrast.
- **Pooling check** (`analysis = ssm_heldout_condition_pooling`). If the
  flexible models were being rewarded for absorbing a condition mixture the
  fixed threshold cannot represent, their held-out advantage over `ddm` would
  be larger for the pooled (`all`) fits than for the Fast and Slow fits scored
  on the same trials. The check compares the two per trial, on held-out
  log-likelihood (summed over folds and divided by the trial count), and
  tests the per-subject difference against zero. Held-out scores carry no
  complexity penalty, so a pooled fit with more trials is not favoured by
  the penalty arithmetic an in-sample BIC comparison would introduce. The
  pooled advantage is the *smaller* one: −0.014 per trial for `urgency`
  (t(31) = −3.33, p = .0022) and −0.010 for `collapsing` (t(31) = −2.73,
  p = .010), so pooling does not inflate either model's advantage.
- **The multiplicative urgency models are the only ones that reproduce the
  error-RT distribution.** Selection says which model predicts best; it does
  not say whether any of them fits. Observed minus predicted decision time in
  seconds, subject-averaged (`ssmdistributioncheckstats`, `condition = all`,
  `trial_class = all`; negative means the model is too slow):

| Model | correct q10 | correct q50 | correct q90 | error q10 | error q50 | error q90 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `urgency` | −0.021 | −0.001 | +0.045 | +0.086 | +0.041 | −0.033 |
| `urgency_free_tau` | −0.024 | −0.017 | +0.050 | +0.082 | +0.036 | −0.015 |
| `urgency_variability` | −0.020 | 0.000 | +0.047 | +0.088 | +0.043 | −0.030 |
| `additive_urgency` | +0.027 | −0.018 | +0.010 | +0.164 | +0.014 | −0.059 |
| `collapsing` | +0.012 | +0.041 | −0.069 | +0.167 | +0.171 | −0.150 |
| `ddm` | +0.118 | +0.025 | **−0.492** | **+0.383** | **+0.324** | −0.326 |
| `ddm_variability` | +0.109 | +0.025 | −0.468 | +0.372 | +0.325 | −0.298 |
| `filtered_fixed` | +0.232 | +0.087 | −0.500 | **+0.564** | **+0.507** | −0.179 |
| `urgency_logodds` | −0.033 | −0.017 | +0.068 | +0.118 | +0.081 | +0.054 |
| `urgency_free_tau_logodds` | −0.036 | −0.023 | +0.073 | +0.113 | +0.081 | +0.062 |
| `additive_urgency_logodds` | +0.013 | −0.035 | +0.036 | +0.213 | +0.063 | +0.014 |
| `collapsing_logodds` | −0.001 | +0.016 | −0.031 | +0.179 | +0.203 | +0.005 |
| `ddm_logodds` | +0.113 | −0.003 | −0.320 | +0.405 | +0.343 | −0.126 |
| `filtered_fixed_logodds` | +0.226 | +0.036 | −0.323 | +0.580 | +0.508 | −0.048 |

  The fixed threshold fails **qualitatively**, not marginally: it overshoots
  the 90th correct percentile by 492 ms and misses the fast errors by 383 ms.
  The three multiplicative urgency models are within 90 ms everywhere and
  within 17 ms at the correct median; `additive_urgency` matches the correct
  distribution as closely but misses the fast errors by 164 ms. With the log
  odds as evidence, multiplicative urgency still tracks the correct
  distribution (within 73 ms) but misses the fast errors by up to 118 ms. This is an
  absolute-fit argument and is stronger than the BIC table, because it does
  not depend on the model set being complete.
- **Every model under-predicts accuracy, and the urgency models are among the
  worst at it.** Held out, observed accuracy is 0.8368; predicted, token
  lead: `ddm` 0.8299, `ddm_variability` 0.8233, `collapsing` 0.8058,
  `additive_urgency` 0.8055, `urgency` 0.8017, `urgency_variability` 0.8017,
  `urgency_free_tau` 0.8002, `filtered_fixed` 0.7993; log odds: `ddm_logodds`
  0.8303, `filtered_fixed_logodds` 0.8058, `collapsing_logodds` 0.8031,
  `additive_urgency_logodds` 0.7994, `urgency_logodds` 0.7955,
  `urgency_free_tau_logodds` 0.7928 (`ssmheldoutpredictions`,
  `condition = all`, mean over trials). Among the token-lead models, apart
  from `filtered_fixed`, last on both, the ordering on accuracy is the
  **reverse** of the ordering on likelihood. The gap is small (3.5 pp for
  urgency) and systematic across all fourteen models, which
  points at a shared feature of the observation model — the 2% lapse
  mixture, or the non-decision floor — rather than at a defect specific to
  urgency. It is stated here rather than absorbed into a fit-quality panel,
  because a reader entitled to the likelihood ranking is also entitled to
  know it does not transfer to accuracy.

**What is identified, and what is not.**

- **Identified: that the time-dependent models predict these data better
  than a fixed threshold, and that the multiplicative urgency models predict
  them better than a collapsing threshold**, in and out of sample. `ddm`,
  `collapsing`, `filtered_fixed`, `urgency` and `additive_urgency` are
  recovered in 51 of 60 simulations in the region these fits occupy, at this
  design's trial count and estimator, when all fourteen models compete; 7 of
  the 9 misses are `additive_urgency` datasets selecting its log-odds version
  or `urgency`.
- **Identified: the individual fitted urgency parameters** —
  `urgency_scale` r = 0.928, `urgency_onset_s` r = 0.911, `drift_scale`
  r = 0.990, `additive_scale` r = 0.967, `collapse_rate` r = 0.912
  (`ssmparameterrecoverystats`, F15).

  Two cautions stand. Each correlation is
  estimated from **12 recovery cases**, so the intervals are wide enough that
  the parameters should not be ranked against one another by r. And
  `boundary_rate` is 0.08–0.83, because truths drawn from real fits inherit
  fits that sit at a range limit — a subject whose `urgency_scale` is pinned
  at 2.0 is still censored, and F14 draws those points as rings for that
  reason.
- **Not identified: `urgency_free_tau` against `urgency`.** Its own
  simulations select it in 4 of 12 cases and `urgency` in 3, so its lead over
  `urgency` in the real data (+0.015 per trial held out) is a better fit, not
  a demonstration that the filter time constant differs from 200 ms. Its
  `urgency_onset_s` recovers at only r = 0.746 [+0.30, +0.92].
- **Not identified: trial-to-trial variability.** The variability models are
  never recovered (above), and their variability parameters do not recover
  (`start_fraction` r = 0.05 and 0.28, `nondecision_spread_s` r = −0.08 and
  0.32 for `ddm_variability` and `urgency_variability`).
- **Not identified: `nondecision_s`, in twelve of the fourteen models**
  (r from −0.49 to +0.50); only `filtered_fixed` and `ddm_logodds` recover it
  (r = 0.999).
  This is mostly a resolution limit: in the four urgency models and
  `additive_urgency` every fitted value lies within one 10 ms solver step
  (0.0001–0.0099 s across the Fast and Slow cells), and in `ddm` and
  `collapsing` the median is 0.006 s, with only a few cells far from the
  floor. A quantity finer than the discretisation that generated it cannot be
  estimated from it. What is fitted is the residual after motor correction,
  which sits at its lower limit ("Non-decision time sits at its lower limit,"
  above), so no individual non-decision estimate should be read.
- **Not identified: that the time dependence is multiplicative.**
  `urgency`, `additive_urgency` and `collapsing` all implement a criterion
  that falls with time. The held-out contrasts prefer the multiplicative form
  to the collapsing threshold, but not to additive urgency (+0.008 per trial,
  p = .35), so "urgency-like time dependence" is what the data establish, not
  "a growing urgency signal multiplying a leaky evidence trace." The
  first-order criterion of F09 points the same way: in simulation, only the
  models whose threshold falls with time produce its decline, and the model
  that commits at a fixed chance of winning produces a rise (+0.075 per s;
  "The reversal follows from the finite horizon," above).
- **Not addressed: reward-rate optimality.** Verified payoff, error and
  timeout penalties, and the complete inter-trial timing were never
  established from the acquisition material, so no optimality claim is made.
  The remaining-token schedule is in the task log (`tTime`, every token's
  time): after the press the tokens jump every 20 ms in Fast blocks and every
  170 ms in Slow blocks, and the trial ends 143 ms and 1,024 ms after the
  press (medians, all 16,324 trials). This is an omission by decision, not an oversight;
  it should not be added without that material found and documented.

**The matched-sequence diagnostic.**

- A frozen stimulus-only matching rule (opposite early evidence sign at jump 3
  with identical lead, equal lead at jump 6, response only after jump 6,
  paired by RMSE) yields 405 Fast and 396 Slow pairs. **No behavioral effect is
  statistically established**: decision-time and accuracy contrasts run
  p = .10 and .62 (Fast) and p = .58 and .42 (Slow)
  (`ssmmatchedsequencestats`).
- **The direction of that null must be stated, and it differs between
  conditions.** This is the only prespecified, model-free test of what
  separates urgency gating from integration — whether old evidence still
  counts once the later evidence is matched — so reporting it as "no effect"
  without its sign lets a null read as support. On the against-minus-for
  **accuracy** contrast (`ssmmatchedsequencepredstats`,
  `ssmmatchedsequenceppc`):

| Condition | observed | `urgency` | `collapsing` | `ddm` | `additive` | obs − urgency | p |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast (29 subj, 405 pairs) | +0.027 | **+0.024** | −0.036 | −0.049 | +0.025 | +0.003 | .95 |
| Slow (31 subj, 396 pairs) | −0.052 | **+0.018** | −0.074 | −0.101 | +0.020 | −0.070 | .28 |

  The urgency models predict a positive contrast in both conditions
  (`urgency` p = .0089 Fast, p = .095 Slow; `urgency_free_tau` p = .0040 and
  .031; `additive_urgency` p = .011 and .098); `ddm` and `collapsing` predict a
  negative one. The observed contrast is positive in Fast, where it sits with
  the urgency models, and negative in Slow, where it sits closest to
  `collapsing` and `ddm` — the models the likelihood comparison rejects.
- **Tested properly as a posterior-predictive check, no model is rejected on
  accuracy.** Pairing observed and predicted contrasts within subject
  (`ssmmatchedsequenceppc`), every observed-minus-predicted accuracy residual
  is consistent with zero (p ≥ .10). On **decision time** the check does
  reject: in Fast every model predicts a negative against-minus-for contrast
  (−22 to −55 ms) while the observed one is +56 ms, and the residual is
  significant for all fourteen (p = .004 to .040); in Slow only `ddm`,
  `ddm_variability`, `filtered_fixed` and `ddm_logodds` are rejected
  (p = .019 to .046). The
  honest summary is that this diagnostic cannot separate the leading models
  at this n — not that it is silent, and not that it supports the winner.
- Some fitted-model contrasts on the same pairs are significant. That does not
  turn a null behavioral diagnostic into mechanism-identifying evidence, and
  the diagnostic is reported as complementary rather than as support.

**Interpretation.**

- The mechanistic comparison converges with the two model-free results that
  point the same way: the proportional Fast/Slow stretch (F06), which bounded
  integration with a moved threshold does not produce, and the
  confidence-at-commitment pattern (F08). Three independent routes, one
  conclusion — **the commitment policy on this task is time-dependent, and
  urgency fits better than a collapsing threshold.** Whether urgency
  multiplies or adds to the evidence is not resolved by these data.
- What this does *not* license is a claim that subjects behave optimally: the
  missing reward specification makes that unaskable. How fast a given
  subject's urgency grows *is* readable — `urgency_scale` recovers at
  r = 0.928 in the fitted region (F15) — except where an estimate is censored
  at its range limit.

**Figure F13 `ssmcomparison-model`** — six panels, mechanism above
adjudication.

| | Panel | Shows |
| :--- | :--- | :--- |
| **A** | Criterion vs. time | What each model claims the policy is: flat integrator threshold, multiplicatively falling urgency criterion, hyperbolically collapsing threshold |
| **B** | Decision variable by trial class, with the urgency criterion dashed | Where commitment happens, and why harder trials commit later |
| **C** | Observed − predicted decision time at the 10th/50th/90th percentile; solid correct, dashed error | Absolute fit. `ddm` misses the 90th correct percentile by −492 ms and fast errors by +383 ms; urgency is within 45 ms and 86 ms |
| **D** | Per-subject in-sample ΔBIC vs. the fixed threshold | The in-sample ranking |
| **E** | The same comparison, held out | The out-of-sample ranking |
| **F** | Held-out contrasts between neighbouring candidates (seven pairs; all 91 are in `ssmheldoutpairwise`) | Which candidate beats which |

Reading rules, each of which is a decision rather than a default:

- **`ddm` is the zero line in D and E**, not a column of zeros — every
  delta is measured against it, and the axis label names it.
- **Colour identifies a model in A, C, D and E only.** A paired difference
  belongs to neither model, so F is neutral and row-labelled. B colours by
  trial class, a disjoint palette scope, and carries its own legend.
- **C is residuals, not an overlay of predicted densities.** Overlaid, the
  predictions are near-superimposed and the panel reads as "all fit about
  equally well", which is false. Correct and error share the x positions so a
  model's two outcomes sit side by side: a model can track the correct
  distribution and still miss the errors badly, which is precisely the fixed
  threshold's failure. The observation is C's zero line and has no legend
  entry.
- **A and B are trimmed** to the last time every subject's fit contributes;
  past it the group mean is taken over a shrinking, self-selected subset.

Statistics are read from `ssmcomparisonstats` (D),
`ssmdistributioncheckstats` (C), `ssmheldoutstats` (E) and
`ssmheldoutpairwise` (F); intervals are the registered ones, never refitted
from the drawn points.


**Figure F14 `ssmcomparison-urgency`** — what does the speed instruction
change about urgency?

| | Panel | Shows |
| :--- | :--- | :--- |
| **A** | Drift scale, Fast vs. Slow | Δ = +0.0290, p < .001 — gain rises under time pressure |
| **B** | Criterion scale | Δ = −0.096 s, p = .030 — urgency rises **faster** under time pressure |
| **C** | Urgency onset | Null, and bounded: \|Δ\| < 0.104 s |
| **D** | Non-decision residual | Null, and bounded: \|Δ\| < 0.00129 s |
| **E** | The criterion-scale contrast: production fit, then the robustness refits | The effect size, and that it survives every refit |

The argument is the *pattern* across A–D: the speed instruction acts on gain
and on how fast urgency grows, **not** on when urgency starts or on motor
delay. That claim rests on two nulls, so C and D carry the smallest effect
each excludes rather than a bare "n.s." — a bound is a result, a p is not.
Both bounds are read from `equivalence_bound` on the registered contrast; the
figure derives no inferential quantity of its own.

The panels carry no explanatory text, so what they encode is recorded here:

- **Lower criterion scale means faster-rising urgency.** It is threshold ÷
  urgency slope, so B's Fast mean sitting *below* Slow **is** the effect. This
  is the one genuine sign trap in Act 3.
- **Ringed points are censored, not estimated** — the optimizer left them
  within 1% of the parameter's upper limit — and pairs touching one are
  **dashed**. A pair censored at both ends would otherwise draw a flat line
  that reads as a measured "no change" the fit never claimed.
- **The censoring is asymmetric in the direction of the effect**: 5 cells in
  Fast against 9 in Slow on criterion scale. E answers that objection: the
  coloured row is the refit with no censored cell (`expanded_bounds`), whose
  contrast is the **largest** of the rows (see the censoring bullet under
  Result, above).
- **E's top row is the production fit; below the rule are the checks on
  it.** Its baseline refit (−0.093) and the production fit (−0.096) are
  different runs agreeing, which is why both are drawn rather than one being
  quoted for the other.

**What this does license, and what it does not.** In the region these fits
occupy, criterion scale recovers at r = 0.928 and urgency onset at 0.911
(F15), so a dot in A–C *is* that subject's fitted value and the panels are
contrasts between measured quantities. Two limits remain: ringed points are
censored at the range limit and are not estimates at all, and D's non-decision
residual does **not** recover for this model ("What is identified, and what is
not"), so no individual value there should be read.


### Post-error slowing is real, but the measure everyone quotes contains two effects

**Result.**

- Against each subject's own mean decision time, trials **after** an error run
  **+105.7 ms** slower, 95% CI [74.5, 136.9], t(31) = 6.90, p = 9.6e-8,
  dz = 1.22. That is post-error slowing.
- Trials **before** an error run **−38.3 ms** *faster*, 95% CI [−58.7, −18.0],
  t(31) = −3.84, p = 5.7e-4, dz = −0.68. That is pre-error speeding, and it is
  a separate effect.
- The conventional local-pair measure, `DT(error+1) − DT(error−1)`, is their
  difference: **+144.0 ms**, 95% CI [105.9, 182.1], t(31) = 7.71, p = 1.1e-8.
  **27% of it is pre-error speeding, not post-error slowing.**
- The classical contrast, post-error minus post-correct, is **+117.6 ms**,
  95% CI [80.9, 154.3], t(31) = 6.54, p = 2.7e-7. The two agree at r = 0.82
  but are not interchangeable: the local pair is positive in **32 of 32**
  subjects, the classical contrast in 29.
- Neither differs between Fast and Slow (post-error slowing Δ = +14.5 ms,
  p = .47, excluding effects larger than 48.6 ms).

Estimates rest on 47–109 complete error pairs per subject, median 81.5
(`posterror`, `posterrorstats`; F16).

**Interpretation.** The local-pair measure exists to remove slow drift in
time-on-task, which the classical contrast is exposed to. It does that, but it
buys the property at the cost of a second effect: it is only post-error slowing
if pre-error trials are typical, and here they are not. This also explains the
otherwise odd result that the "stricter" measure returns the *larger* number —
it is not stricter, it is broader, because the classical contrast never touches
pre-error trials. Neither measure is clean, which is why both are reported.
`robust` in the derivative names local temporal *matching*, not a robust
estimator; no trimming or median is involved.

### The previous outcome shifts which side is chosen, and choices mildly alternate

**Result.**

- Subjects repeat their previous side **0.498** of the time after a correct
  trial and **0.441** after an error: Δ = **+0.057**, t(31) = 5.10, p = 1.6e-5,
  dz = 0.90. Both sit near chance because the correct side is counterbalanced,
  so this is a lose-shift bias rather than a side preference.
- The lag-1 autocorrelation of chosen side is **−0.029**, 95% CI
  [−0.052, −0.007], t(31) = −2.65, p = .012, dz = −0.47 — small but reliable,
  and negative in 23 of 32 subjects (`choicehistory`, `choicehistorystats`;
  F17).

**Interpretation.** Both effects are alternation, not perseveration: an error
makes a switch more likely, and side alternates slightly overall. The
autocorrelation is a group tendency rather than a strategy every subject shows,
and at −0.029 it is far too small to confound the condition contrasts, which is
the reason it is measured.

### Individual differences are one speed axis, and the Fast/Slow adjustment is not on it

**Result.**

- The log-odds slope (`criterion_slope_log_odds_per_second`) is the slope of
  the exact log odds of SPD against decision time, from the criterion-scale
  comparison (F09).
- The seven per-subject measures spread widely across the cohort
  (`individualprofile`, n = 32; min–median–max):

| Measure | Min | Median | Max |
| :--- | ---: | ---: | ---: |
| Mean decision time (ms) | 582 | 1199 | 2024 |
| Accuracy (%) | 78.5 | 83.5 | 90.1 |
| Evidence sensitivity (accuracy log odds per unit) | 4.74 | 9.21 | 17.97 |
| Log-odds slope (per second) | −0.137 | +0.380 | +0.890 |
| Criterion slope (SumLogLR per second) | −0.423 | −0.094 | +0.211 |
| SAT adjustment, Slow − Fast (ms) | −137 | +115 | +454 |
| Lapse rate | 0 | 0 | 0.0056 |

  The two slope measures disagree on sign across subjects — the log-odds slope
  is positive in 31 of 32 and the criterion slope in 10 of 32 — because they
  are fitted on different evidence scales, not because subjects disagree about
  the direction of the effect. The Fast/Slow adjustment is positive in 28 of
  32.
- **Six of the 21 pairwise correlations reach p < .05**, uncorrected
  (`individualcorrelations`, Pearson, n = 32, df = 30; Spearman ρ alongside):

| Pair | r | p | ρ |
| :--- | ---: | ---: | ---: |
| mean DT × evidence sensitivity | **−0.814** | 1.5e-8 | −0.842 |
| mean DT × criterion slope | **−0.601** | 2.7e-4 | −0.633 |
| log-odds slope × criterion slope | **+0.558** | 9.1e-4 | +0.469 |
| mean DT × accuracy | +0.460 | .0080 | +0.435 |
| accuracy × criterion slope | −0.405 | .021 | −0.329 |
| criterion slope × evidence sensitivity | +0.398 | .024 | +0.452 |

- **Every one of the six involves mean decision time or the first-order
  criterion slope**, and those two correlate with each other at r = −0.601.
  Slower subjects are more accurate, have more negative first-order criterion
  slopes, and gain less accuracy per unit of early evidence. Mean decision
  time does not track the log-odds slope (r = +0.145, p = .43).
- **The two slope diagnostics agree only moderately, at r = +0.558.** The
  first-order chosen-target criterion slope and the exact log-odds slope are
  the two evidence scales of F09, fitted on the same trials; across subjects
  they order the cohort similarly but far from identically (ρ = +0.469).
- **The Fast/Slow adjustment correlates with nothing.** Its largest
  correlation with any other measure is **+0.282** (lapse rate, p = .12), and
  with mean decision time it is −0.200, p = .27. Across the six pairs it
  enters, no p falls below **.12**.
- **Rank and product-moment mostly agree.** Spearman reproduces five of the
  six significant Pearson correlations and adds none; the exception is
  accuracy × criterion slope (r = −0.405, p = .021 against ρ = −0.329,
  p = .066).
- **No multiplicity correction is applied**, here or anywhere in this document
  (`docs/data_contract.md`). Twenty-one tests at α = .05 expect about one false
  positive by chance, and the six are not equally secure: three sit at 1.5e-8,
  2.7e-4 and 9.1e-4, while +0.460 (p = .0080), −0.405 (p = .021) and +0.398
  (p = .024) are the three that would not survive a Bonferroni correction. The
  strongest three are the ones the argument leans on.
- The strongest correlation that does **not** reach significance is the SAT
  adjustment × lapse rate (+0.282, p = .12), followed by accuracy × lapse rate
  (−0.258, p = .15).

**Interpretation.**

- **The dominant structure is a single speed axis.** Mean decision time and
  the first-order criterion slope correlate with each other, and every
  reliable correlation involves one of them. This cohort does not show
  independent "accuracy" and "speed" traits that trade off; it shows one
  ordering of subjects that the other measures project onto.
- **The r = +0.558 agreement is a validity check, not a finding about
  subjects.** It says the first-order and exact-posterior criterion
  diagnostics partly identify the same subjects as steep or flat despite being
  different scales. It is not evidence that the two are interchangeable: F09
  shows their *group* slopes differ in sign, and at r = +0.558 they do not
  rank subjects interchangeably either.
- **The Fast/Slow adjustment being unrelated to everything else is the useful
  null here.** The manipulation Acts 2–3 lean on is an independent trait in
  this cohort: how much a subject speeds up under time pressure is not
  predictable from how fast, how accurate, or how steep they are. That is what
  makes the Fast/Slow contrast a manipulation rather than another expression of
  the speed axis — and it is why F06's condition effect cannot be re-described
  as a between-subject difference.
- **This is a correlational description of 32 subjects and should be read as
  one.** At this n the individual coefficients are imprecisely estimated, the
  tests are uncorrected, and all six involve one of two correlated variables,
  so their apparent agreement is partly arithmetic. The claim the document
  rests on is the qualitative one — a single axis, with the SAT adjustment off
  it — not any particular r.

Figure: `individualcorrelations-structure` (F18) — A is the full 7 × 7
correlation matrix, lower triangle without the diagonal, colour for r and the
significance marker in each cell; B–F magnify the five significant pairs with
the largest |r|, strongest first, with an OLS line and its 95% band (display
only; r and its marker are read from the derivative). The sixth significant
pair (criterion slope × evidence sensitivity, r = +0.398) appears only in A.
B–F are **selected on significance**, so they are a gallery of significant
results by construction and cannot say how many pairs reached the bar — A is
the only panel that can, and it says six of twenty-one. The figure carries no
note of its own, so its caption must state: Pearson r, n = 32, uncorrected
across 21 pairs; in A colour is r and a blank cell is tested and not
significant.

### Cross-species translation: where these numbers meet the monkey literature

**Not a finding — a cross-reference.** `speciescomparison` collects the ten
measures the monkey tokens-task literature states its results in, computed on
this cohort (n = 32), so the two can be read against each other without
re-analysing either. Every value in it is already reported in the act that
produced it, with the context that makes it interpretable. What this table adds
is only the last column: which published analysis each one lines up against.

| Measure (`speciescomparison`) | Reported in | Comparable published measure |
| :--- | :--- | :--- |
| `decision_time_{easy,ambiguous,misleading}_ms` | "Decision time by trial class" (F07) | DT by class (Cisek et al. 2009) |
| `success_probability_at_decision_{easy,ambiguous,misleading}` | "Success probability at decision" (F08) | SP at decision by class (Thura et al. 2012) |
| `criterion_slope_sum_log_lr_per_second` | "The declining evidence criterion is an artifact of the evidence scale" (F09) | evidence at commitment (Cisek et al. 2009) |
| `urgency_minus_integrator_bic` | "Urgency gating beats fixed-threshold integration" (F13) | urgency gating preferred over integration (Cisek 2009; Thura 2012) |
| `urgency_scale_criterion_seconds` | same, Act 3 (F14) | urgency signal fit (Thura & Cisek 2014; Carland et al. 2019) |
| `urgency_scale_fast_minus_slow` | same, Act 3 (F14) | urgency differs Fast/Slow (Cisek et al. 2009) |

Three things this table is not, and one it cannot be:

- **It is not a comparison.** Published monkey values are absent from the
  derivative and from this document by design. Transcribing them would mean
  lifting numbers from figures fitted under different task parameters, session
  structures and subject counts, and any side-by-side display invites reading
  them as a common analysis. The comparison is textual and belongs to the
  reader.
- **Its `t` and `p` columns are not results.** The derivative tests every row
  against zero. That is meaningful for the criterion slope, the BIC margin and
  the Fast − Slow contrast, and meaningless for the other seven: a decision
  time cannot be zero, and a 2AFC success probability is at chance at 0.5, not
  0. Read those rows in the acts that report them, where they are tested
  against the null that applies.
- **It has no figure.** Ten numbers reported elsewhere, drawn as a chart,
  add nothing the acts do not already carry — and a forest plot of
  incommensurate measures sharing a zero reference that is wrong for seven of
  them misleads actively.
- **Two comparisons in that literature have no row at all.** Movement duration
  and the decision/movement covariation both need a movement measure, and the
  logs do not record one: `tEnterCenter` and `tExitCenter` are written from the
  same LabVIEW event (Known Issues, Stage 1). They are absent, not
  approximated.

### Deliberate deviations from the preprint's analysis

Rows marked † do not reproduce the preprint's statistic, because the
statistic itself is confounded. The deviation is listed here rather than
silently applied.

- **† Fast vs Slow errors → accuracy.** The preprint compares error *counts*
  between conditions. Fast blocks contain more trials than Slow blocks (281
  vs 229 per subject here) because each Fast trial is shorter and the block
  duration is fixed, so the count comparison is confounded by trial number:
  more trials produce more errors at equal skill. Reproducing it exactly
  gives 46.3 vs 36.9, `t=6.06`, `p=1.0e-6` — a clean replication of a number
  that does not mean what it appears to. The error *rate* shows no condition
  effect (0.836 vs 0.839, `t=-0.61`, `p=.55` over all task trials; 0.716 vs
  0.707, `p=.26` restricted to classified trials), and the same null appears
  in the factorial test (`conditionclassstats`, accuracy × condition,
  ηp² = .04, `p=.26`; F05). **The speed manipulation changed decision time
  without changing accuracy.**
- **The motor baseline is estimated per response side.** The preprint
  subtracts one pooled RT latency per subject. The RT runs contain no
  deliberation, yet they show a reliable hand difference — right 442.3 ms vs.
  left 455.3 ms, Δ = 13.0 ms, t(31) = 2.97, p = .0057, as the mean of each
  run's mean (the estimator `calculate_motor_baseline_by_side` stores in
  `motor_baseline_ms`) — so a pooled baseline
  leaves a purely motor asymmetry inside `dt_ms`. Each trial is corrected
  with the baseline for the hand that answered it (a hand with no usable RT
  response falls back to the pooled value). Effect: the left-minus-right
  asymmetry in decision time drops from +22.8 ms (p = .023) to +9.8 ms
  (p = .354), while **every conclusion elsewhere is unchanged** (Slow − Fast
  +127.4 → +127.1 ms with identical t and p). The decision time at which
  `spd` counts the tokens seen shifts by 10.4 ms on average under the
  per-hand baseline, which SPD uses.
- **Trial classification uses the correct-target design frame.** The
  preprint classified by the logged chosen-target success probability
  (`nProb`). This is the deviation that reverses the
  ambiguous-vs-misleading result; mechanism and evidence in
  "Trial-classification reference frame," above.

## Act 3 method and provenance: the Thura et al. (2012) mechanistic test

The result and its interpretation are above, under "Urgency gating beats
fixed-threshold integration, and beats a collapsing threshold." What follows
is method and provenance, not result.

### Model specification

Primary source: Thura, Beauregard-Racine, Fradet, and Cisek (2012), "Decision
making by urgency gating: theory and experimental support," *Journal of
Neurophysiology*, 108, 2912-2930, doi:10.1152/jn.01071.2011. The paper
proposes a mechanistic account (low-pass filtered evidence multiplied by a
growing urgency signal, against a fixed threshold) alongside the descriptive
criterion plot. Our tokens jump every 200 ms and remain visible, so the
filtered models hold the filter time constant at 200 ms, the value Cisek et
al. (2009) fitted on this task (the paper used 100 ms for random dots), and
`urgency_free_tau` fits it.

Fourteen models are implemented in the package
`meg_tokens/behavior/analyses/sequential_sampling/` (`models.py` defines
them), selected with `behavior ssm-fit`, and fit to identical trials,
response definition, motor-time correction, likelihood, and validation folds.
The first four form a 2 × 2: summed or low-pass filtered (200 ms) evidence,
against a fixed or a falling threshold. `urgency_free_tau` fits the filter
time constant, `additive_urgency` adds urgency to the filtered evidence
instead of multiplying it, and the two
variability models add trial-to-trial variability in starting point and extra
delay to the integrator and to urgency.

1. `ddm`: summed (un-leaky) evidence against a fixed threshold `bound`.
2. `collapsing`: summed evidence against a hyperbolically collapsing threshold
   `bound / (1 + collapse_rate · t)`, included because it can mimic the same
   declining criterion.
3. `filtered_fixed`: evidence low-pass filtered over 200 ms against a fixed
   threshold; `urgency` without urgency.
4. `urgency`: the primary 2012 reproduction. Evidence low-pass filtered over
   200 ms (`FILTER_TAU_S = 0.2`) is multiplied by a linear urgency signal
   against a fixed threshold, which is the same as the filtered evidence
   against the criterion `urgency_scale / (t + urgency_onset_s)`. Where the
   parameter ranges overlap this is the `collapsing` hyperbola
   (`urgency_scale = bound / collapse_rate`,
   `urgency_onset_s = 1 / collapse_rate`).
5. `urgency_free_tau`: `urgency` with the filter time constant fitted between
   0.02 and 10 s, written in leak form `leak_gain · evidence − x / tau`
   (Trueblood et al. 2021). At a long time constant it integrates.
6. `additive_urgency`: the same 200 ms filtered evidence as `urgency`, with a
   linear urgency signal added rather than multiplied. Two channels carry the
   filtered evidence for each target (`x` and `-x`), each receives
   `additive_scale · t`, and both share the threshold `bound`; the leading
   channel reaches it when `|x| + additive_scale · t >= bound`. That is the
   filtered evidence against the linearly falling threshold
   `bound − additive_scale · t` (floored at 0.01). Thura et al. (2012) discuss
   additive and multiplicative combinations of evidence and urgency; with
   `filtered_fixed` (no urgency) and `urgency` (multiplicative, hyperbolic
   fall) it completes the filtered family.
7. `ddm_variability` and 8. `urgency_variability`: `ddm` and `urgency` with a
   starting point drawn uniformly within ± `start_fraction` (0–0.9) of the
   initial threshold and a delay drawn uniformly between `nondecision_s` and
   `nondecision_s + nondecision_spread_s` (0–0.3 s), so the delay is never
   below `nondecision_s` (Smith & Ratcliff 2022; Hawkins et al. 2015).
9–14. `ddm_logodds`, `collapsing_logodds`, `filtered_fixed_logodds`,
   `urgency_logodds`, `urgency_free_tau_logodds` and `additive_urgency_logodds`:
   models 1–6 with one change, the evidence they receive. Models 1–8 receive
   the token lead of the correct target; these receive the log odds that the
   correct target wins, `log(SP / (1 − SP))`, with `SP` the probability that it
   ends with at least 8 of the 15 tokens given the tokens shown and the
   remaining tokens equally likely to go either way (Cisek et al. 2009,
   Eq. 5). Cisek et al. (2009, Eq. 23) write the evidence of the
   urgency-gating model as these log odds and use the token lead (SumLogLR) as
   its first-order estimate; the two agree early in a trial and diverge late,
   where the same lead is worth more. The log odds enter exactly where the
   lead does: the integrators sum `drift_scale · evidence`, the filtered
   models filter it. Once a target holds 8 tokens the log odds are infinite;
   they are held at `log(255)` (`LOG_ODDS_CAP`), the largest finite value
   before the outcome is decided (7 tokens to none, 8 to come). Equations,
   parameters, ranges and fit settings are those of the base model.
   `filtered_fixed_logodds` commits when the low-pass filtered chance of
   winning reaches a fixed level, the rule a falling token-lead criterion
   cannot rule out (F09); `urgency_logodds` against it is the urgency test on
   that input (F22). The variability models have no log-odds version: their
   variability terms were not recovered on the lead.

Shared conventions: decision time runs from the go cue, the first token jumps
about 214 ms after it and the rest every 200 ms; after the 15th token the
evidence holds its last value; PyDDM absorbing finite-grid first passage
(`dt=0.01`, `dx=0.01`, no separate overshoot correction) over one 8 s horizon
for every fit, held-out score, simulation and prediction (the longest decision
time is shorter; a decision time within one solver step of it is an error);
2% uniform contaminant/lapse mixture over that horizon; hand-specific motor-corrected nondecision time per
subject x condition x model; the canonical `primary_analysis_eligible` trial
set; maximum-likelihood fitting with three seeded starts for production
full-data fits, finite-difference Hessian SEs on final fits (steps of 1% of
each parameter's range, at least three solver steps for `nondecision_s`;
parameters at a range limit, or too close to one for the difference stencil,
are held at their estimate and get no SE). The filter time
constant, solver step and parameter ranges are passed to every fit as
`FitSettings`; a robustness refit changes them there.

The comparison is not an optimality test unless reward values,
movement/nondecision timing, and intertrial timing are verified from the
acquisition/task specification. Those inputs are not part of the current
trial-feature contract, so no reward-rate claim is made by default.

### Scope and outputs

**Scope.** Production fit (32 subjects x 3 conditions x 14 models, three
starts), held-out three-fold evaluation, parameter and model recovery
(12 repetitions), robustness refits in four configurations (`baseline`,
`solver_20ms`, `expanded_bounds`, `nondecision_below_zero`), the frozen
matched-sequence diagnostic, and the fitted-distribution checks. All 1,344
production fits and all 4,032 held-out cells converged, and the four
robustness configurations give 5,376 rows. Workflow
code lives in `meg_tokens/workflows/sequential_sampling.py`. Each stage's
sidecar records its `git_commit` and `source_tree_sha256`.

**Outputs.** Derivatives at
`BIDS/derivatives/sub-group/beh/` (`desc-ssm*`, TSV with JSON sidecars).
Figures F13-F15:
`sub-group_task-tokens_desc-ssmcomparison-{model,urgency}_behavior.*` and
`desc-ssmparameterrecovery-identifiability_behavior.*` in `.../sub-group/fig/`;
the report summaries F22 and F24-F26 draw from the same derivatives.

## References

- Thiery T., Rainville P., Cisek P., Jerbi K. (2022). *Distinct trajectories in
  low-dimensional neural oscillation state space track dynamic decision-making
  in humans.* bioRxiv
  [10.1101/2022.06.14.494674](https://doi.org/10.1101/2022.06.14.494674).
- Cisek P., Puskas G.A., El-Murr S. (2009). *Decisions in changing conditions:
  the urgency-gating model.* J Neurosci 29(37):11560–11571.
  [10.1523/JNEUROSCI.1844-09.2009](https://doi.org/10.1523/JNEUROSCI.1844-09.2009).
- Thura D., Beauregard-Racine J., Fradet C.-W., Cisek P. (2012). *Decision
  making by urgency gating: theory and experimental support.* J Neurophysiol
  108:2912–2930.
- Thura D., Cisek P. (2014). *Deliberation and commitment in the premotor and
  primary motor cortex during dynamic decision making.* Neuron 81:1401–1416.
- Carland M.A., Thura D., Cisek P. (2019). *The urge to decide and act:
  implications for brain function and dysfunction.* The Neuroscientist.
- Hawkins G.E., Forstmann B.U., Wagenmakers E.-J., Ratcliff R., Brown S.D.
  (2015). *Revisiting the evidence for collapsing boundaries and urgency
  signals in perceptual decision-making.* J Neurosci 35(6):2476–2484.
  [10.1523/JNEUROSCI.2410-14.2015](https://doi.org/10.1523/JNEUROSCI.2410-14.2015).
- Trueblood J.S., Heathcote A., Evans N.J., Holmes W.R. (2021). *Urgency,
  leakage, and the relative nature of information processing in
  decision-making.* Psychol Rev 128(1):160–186.
  [10.1037/rev0000255](https://doi.org/10.1037/rev0000255).
- Smith P.L., Ratcliff R. (2022). *Modeling evidence accumulation decision
  processes using integral equations: urgency-gating and collapsing
  boundaries.* Psychol Rev 129(2):235–267.
  [10.1037/rev0000301](https://doi.org/10.1037/rev0000301).
- Barendregt N.W., Gold J.I., Josić K., Kilpatrick Z.P. (2022). *Normative
  decision rules in changing environments.* eLife 11:e79824.
  [10.7554/eLife.79824](https://doi.org/10.7554/eLife.79824).
- PyDDM — generalized drift-diffusion modelling:
  [pyddm.readthedocs.io](https://pyddm.readthedocs.io/).
