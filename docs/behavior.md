# Behavior

| Stage | Command | Purpose | Input → Output |
| :--- | :--- | :--- | :--- |
| 0: Raw BIDSification | `meg stage-raw`, `meg apply-raw-staging` | Match raw CTF/TDMS media to behavioral runs by inter-trial-interval fingerprint and copy it into a BIDS layout | Raw CTF `.ds` + `.tdms` → `BIDS/sub-*/{meg,anat}` and a minimally-parsed `BIDS/sub-*/beh/*_beh.tsv` |
| 1: Behavioral Log Parsing | `behavior ingest` | Turn the raw per-run TDMS transcription into an analysis-ready table, inferring trial class for random (`x`) trials | `BIDS/sub-*/beh/*_beh.tsv` → one derivative table per run |
| 2: Behavioral Metrics Extraction | `behavior analyze` | Derive the canonical trial-feature and subject-summary tables every downstream analysis reads | Stage 1 tables → trial-feature, summary, and group-stats tables |
| 2b: Behavioral Characterization | `behavior characterization`, `behavior ssm-fit` | Run the fixed analysis battery: distributions, design effects, evidence/criterion, sequential-sampling model fits, trial history, and individual differences | Stage 2 tables → the analysis battery |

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
(`sub-group_task-tokens_desc-<name>_beh.tsv`) and, where applicable, a
matching `<name>stats` group-statistics derivative.

### `behavior/analyses/distributions.py`

- `spdcumulative` — SPD cumulative distributions by trial class, over every
  primary trial with an SPD, reported pooled and as the mean of per-subject
  curves.
- `dtdistribution`, `dtdistributionstats` — subject-level DT quantiles,
  skewness, and kurtosis per condition, class, and condition × class cell;
  class and Fast/Slow contrasts on each statistic.
- `dtgeometry`, `dtgeometrystats` — for each decision-time contrast (Fast vs.
  Slow and the three difficulty pairs), whether the two distributions differ
  by a fixed delay, a proportional stretch, or a change of shape: quantile
  differences and log ratios, SD/CV against what each model predicts, a
  per-subject stretch factor, and the KS ladder before and after removing a
  median offset and a median factor.

### `behavior/analyses/design_effects.py`

- `conditionclass`, `conditionclassstats` — DT and accuracy for all six
  condition × class cells, with a fully within-subject 2 × 3 ANOVA (main
  effects and interaction, each against its own `effect × subject` error term).
  Effects with more than one numerator degree of freedom carry Greenhouse–Geisser
  sphericity corrections (`gg_epsilon`, `p_gg`) alongside the uncorrected
  statistics.
- `conditionclasscontrasts` — the planned contrasts that ANOVA cannot state:
  per-class Fast→Slow stretch factors (geometric mean, bounded on log
  ratios), their additive counterparts, the easy-vs-misleading bound on the
  leftover additive interaction, and each class's accuracy against chance.
- `choiceside`, `choicesidestats` — left/right choice proportions, DT
  asymmetry, and accuracy asymmetry, overall and per condition.
- `conditionorder`, `conditionorderstats` — first-block counterbalancing from
  the session clock (`nInitialTime`), which recovers block order since Fast
  and Slow blocks interleave and `nTrialIndex` restarts at 1 in each run.
- `withinblockdecile` — within-block decision-time profile resolved into
  deciles cut *within each block*, observed and trial-class-adjusted, per
  condition.
- `lapses`, `extremedt` — no-response outcomes summarized by LabVIEW code;
  extreme DTs flagged per subject at a robust median-absolute-deviation cutoff
  and never removed.

### `behavior/analyses/evidence.py`

- `criterionscale`, `criterionscaleprofile`, `criterionscalestats` — the
  evidence criterion against decision time on both available scorings
  (first-order SumLogLR and the exact posterior in log odds), fitted on the
  one trial set where both are defined. Reports each scale's slope, the
  bounded Fast/Slow contrast, a test of departure from linearity, and the
  paired between-scale contrast.

Two evidence scales are kept distinct. `sum_log_lr_at_decision` is the exact
posterior log odds from Equation 1; certainty is reported at ±log 255 rather
than propagated as infinity. The criterion analysis instead follows Cisek et
al. (2009): first-order chosen-target `SumLogLR`, a fixed log-likelihood
increment per token and therefore proportional to the selected-minus-
unselected token count. It is derived from `token_lead_at_decision` and
`isCorrect` in `behavior/analyses/evidence.py`; it is not silently equated
with the horizon-dependent exact posterior.

- `reversecorrelation`, `reversecorrelationstats` — per-subject logistic
  weights for each of the first eight jumps, tokens after commitment coded as
  unseen, plus a model-free kernel and a Fast/Slow comparison per jump.
- `conditionalaccuracy` — per-subject accuracy across within-subject DT
  quantiles per condition, resolved by trial class (including `unclassified`)
  and reported observed and class-adjusted. Bins are cut on all of a subject's
  trials, so the class rows partition the pooled row and every class is read
  at the same decision times.
- `continuousevidence`, `continuousevidenceprofile`, `continuousevidencestats`
  — early evidence (the design's success probability after 3 of 15 tokens) and
  what it predicts, over every task trial including unclassified random ones.
  The per-subject fits regress DT on evidence strength and accuracy on signed
  evidence, and each carries `n_predictor_levels`, because three tokens admit
  only four splits: those coefficients are contrasts between two and four
  levels, not tested linear trends. The profile resolves every level by trial
  class, and `continuousevidencestats` registers the contrast between classes
  at a level (including the omnibus repeated-measures ANOVA with `gg_epsilon`
  and `p_gg`), the contrast between levels within a class, and the bounded
  Fast/Slow contrast on each coefficient.

### `behavior/analyses/sequential.py`

- `posterror`, `posterrorstats` — the local pair `DT(error+1) − DT(error−1)`,
  decomposed against each subject's own mean into post-error slowing and
  pre-error speeding, with the classical post-error−post-correct contrast
  beside it. Adjacency is broken by any gap in `run_trial_index`.
- `choicehistory`, `choicehistorystats` — win-stay/lose-shift and lag-1 side
  autocorrelation.

### `behavior/analyses/sequential_sampling/`

- `ssmcomparison`, `ssmcomparisonstats`, `ssmtimecourse`,
  `ssmtrialpredictions`, `ssmdistributionchecks`, `ssmdistributioncheckstats`,
  `ssmboundaryaudit`, `ssmheldout`, `ssmheldoutstats`, `ssmheldoutpairwise`,
  `ssmrobustness`, `ssmrobustnessstats`, `ssmparameterrecovery`,
  `ssmparameterrecoverystats`, `ssmmodelrecovery`, `ssmmodelrecoverystats` —
  sequential-sampling model fits, out-of-sample evaluation, absolute-fit
  distribution checks, robustness refits, and parameter/model recovery across
  fourteen models fit to the same trials under one observation model: the
  Thura et al. (2012) urgency-gating reproduction,
  doi:10.1152/jn.01071.2011, a fixed-threshold integrator, a
  collapsing-threshold integrator, filtered evidence against a fixed
  threshold, urgency gating with a fitted filter time constant, filtered
  evidence with additive urgency, the integrator and urgency models with
  trial-to-trial variability, and six of these driven by the log odds of
  winning instead of the token lead. Fitting uses three seeded starts
  (`FIT_N_STARTS = 3`) across every stage (`behavior ssm-fit`, `ssm-evaluate`,
  `ssm-robustness`, `ssm-recovery`) followed by the corresponding aggregation
  commands (`ssm-aggregate`, `ssm-evaluate-aggregate`,
  `ssm-robustness-aggregate`, `ssm-recovery-aggregate`). Every candidate is
  reported with log-likelihood, AIC, BIC, and the criterion difference against
  the integrator fit; `ssmcomparisonstats` counts the subjects each model
  wins, tests that difference across subjects, and carries the paired
  Fast-minus-Slow contrast on every fitted multiplicative-urgency parameter.
  The fourteen models, why each is included, and the shared conventions are
  documented under "Model specification," below.

### `behavior/analyses/individual.py`

- `individualprofile`, `individualcorrelations` — subject-level SAT
  adjustment, log-odds criterion slope
  (`criterion_slope_log_odds_per_second`), first-order criterion slope,
  evidence sensitivity, accuracy, and lapse rate, correlated pairwise.
  `behavior characterization --neural-metrics` additionally joins a
  subject-level MEG table into `individualprofile`.

## Figures

Publication figures and the cohort summary table are generated from the group
derivatives by three scripts in `scripts/`:

- `scripts/figures/behavior_figure1.py` — main Figure 1 (task schematic,
  behaviour, commitment rule, and held-out model comparison) and shared panel
  builders.
- `scripts/figures/behavior_figures.py` — main Figure 1, Supplementary
  Figure S1 (condition order, response side, block and within-block decision
  time, decision-time percentiles, conditional accuracy by class and pooled),
  Supplementary Figure S2 (multiplicative urgency vs. filtered fixed
  threshold, residual decision-time percentiles, evidence held at commitment
  and psychophysical kernel against model predictions, criterion slopes,
  robustness refits, and model and parameter recovery), and Supplementary
  Table 1 (per-participant cohort summary).
- `scripts/ssm_predictive_checks.py` — model-predicted behaviour
  (`predictive_criterion`, `predictive_criterion_profile`,
  `predictive_kernel`, `predictive_summary`), urgency time courses
  (`urgency_time_course`, `urgency_time_course_stats`), and high-SPD error
  counts (`high_spd_errors`) consumed by Figure 1 and Supplementary Figure S2.

### Plotting invariants

- **Inferential statistics come from derivatives.** Every `t`, `p`, `F`, `df`,
  `dz`, `ηp²`, and `r` drawn on a figure is read from a persisted group
  derivative or predictive-check table rather than recomputed in plotting code.
- **Decision time is `dt_ms`, never `rawRT`.** The per-hand motor baseline is
  subtracted in Stage 2.
- **Trial selection and case normalisation.** Trial-level layers select
  `primary_analysis_eligible == True` and finite `dt_ms`, normalize condition
  labels to lowercase at joins, and exclude `RT` rows.
- **95% confidence intervals throughout, of two kinds.** Points or curves
  compared across conditions within participants carry Cousineau–Morey
  within-participant 95% confidence intervals, normalised over the conditions
  the panel compares: Figure 1e (the six condition × class cells), 1f (all
  class × level points drawn), 1i (Fast and Slow at each time), Supplementary
  Figure S1g (Fast and Slow at each percentile), the bands in S1e, S1f, S1h
  and S1i (the points of each curve) and the group-mean error bars in S2e (the
  two scales). Single per-participant quantities carry Student-t 95%
  confidence intervals across participants (`df = n − 1`): Figure 1d, S1a–d,
  S2c, S2d and S2f. No table or figure reports a standard error of the mean.
- **Downstream tables without paper figures.** `posterror`, `posterrorstats`,
  `choicehistory`, `choicehistorystats`, `individualprofile`,
  `individualcorrelations`, and `ssmtrialpredictions` are computed and
  persisted in `BIDS/derivatives/sub-group/beh/` for downstream analyses,
  including MEG joins.

## Known Issues (Stage 0–1)

Data-quality issues inherited from the original recording and parsing code,
how each was handled, and its impact.

### Stage 0: Raw BIDSification

| Issue | Handling | Impact |
| :--- | :--- | :--- |
| 3 non-standard `.tdms` filenames (scratch fragments: H03 `temp_180214.tdms`, H18 `temp_181024.tdms`, H23 `temp_181121.tdms`) | Explicit `behavior_ignore_files` allowlist; any other non-matching file still errors | 320/323 retained runs |
| H01, H05 raw-session duration counts don't match 8-Slow/Fast + 2-RT | Inter-trial-interval fingerprint matching (`meg_tokens/meg/raw_staging.py`), cross-referenced against the acquisition notebook (H01 labeled `Pilot01` there) | H05 RT1 confirmed unmatched — real gap, not ambiguity |
| H01 Slow3, H06 Slow2, H10 Fast2: Start-pulse count mismatch at the trailing boundary | `KNOWN_TRAILING_TRIAL_MISMATCHES`, staged with a note instead of sent to review | 3 runs recovered |
| H06 Start/Go trigger codes swapped vs. every other subject | `SUBJECT_TRIGGER_CODES` in `meg_bids.py` (event code `524288` is Start for H06, `262144` elsewhere) | H06 matches and epochs correctly |

Permanent gaps — H05 RT1 (no raw MEG counterpart; excluded from H05's
MEG-joined analyses) and empty-room, H07/H10 anatomy, and H26/H27's corrupt
empty-room (redirected to `_02.ds`) — are in `docs/data_contract.md`, "Known
dataset gaps".

### Stage 1: Behavioral Log Parsing

| Issue | Handling | Impact |
| :--- | :--- | :--- |
| 226 trials never started (`nOutcome==7003`, no go cue) | Retained in Stage 1; excluded from behavioral counts, sequential adjacency, and MEG event matching | Never-started trials do not enter task summaries or bridge post-error pairs |
| Movement time not recorded — `tEnterCenter` and `tExitCenter` written from the same LabVIEW event | `tEnterCenter` is not parsed during TDMS ingestion; no movement measure is computed | Response-vigor analysis omitted |
| `nTrialIndex` doesn't order blocks within a session (session-scoped counter, resets inconsistently) | Block-order analysis (`conditionorder`) uses `nInitialTime` (session clock) instead | Correct block order; confirms Fast/Slow blocks interleave |
| Unused LabVIEW fields (`nProb`, `nTokenNum`, `tEnterCenter`) | Not parsed during TDMS ingestion; success probability is computed analytically from `sTokenDirs` and token timestamps (`tTime`) | No reliance on runtime LabVIEW probability formatting |
| Classifying by chosen-target `nProb` (preprint method) is response-confounded | Classify by the correct-target profile from `sTokenDirs` instead; recorded labels (`e`/`a`/`m`) preserved verbatim, deterministic rule applied only to random (`x`) trials | See Findings, below |

## Findings

Ordered as a scientific argument:

- Cohort composition and data quality first.
- Checks on block order and response side next.
- The classification reference frame used by the class-based results.
- Finally the condition, difficulty, distribution, confidence, evidence, mechanistic modelling, sequential, and individual-differences results.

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
  subject. Class-keyed analyses run on the 57% that carry a class.
- Accuracy 78.5–90.1% (mean 83.7); motor baseline 367–574 ms (mean 449,
  averaged per subject in `summary` over `primary_analysis_eligible` trials
  only). Motor baseline does not track accuracy across subjects (r = +0.24,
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
  5 MAD threshold. **Nothing is removed** — extremes are flagged and counted
  per subject (`extremedt`), never dropped.
- The one-sidedness is expected rather than suspicious: decision time is
  bounded below by the motor baseline and above by the 15-jump deadline, so
  the distribution has a long right tail and no room for a symmetric one.
- **H20 is worth naming but not excluding.** Contributing 46% of the extremes
  is an outlier in *variability*, not in central tendency, and the MAD
  criterion is per subject, so the flag already accounts for that subject's
  own scale. Any analysis sensitive to tail behaviour should check its
  influence explicitly.

### Block order does not explain the Slow − Fast effect

**Result.**

- Subjects were counterbalanced on which condition they met first: 15
  Fast-first, 17 Slow-first (`conditionorder`, assigned from
  `initial_time_ms`, not run numbers).
- **The Slow − Fast effect holds independently in both order groups**, which
  is what counterbalancing has to establish (`conditionorderstats`, rows with
  `test = one_sample_vs_zero`):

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
  a subject started on, they showed the effect. Thus the Fast/Slow proportional
  stretch is not an artifact of practice or order.
- The between-group comparison is uninformative in both directions. It gives
  no reason to suspect an order effect and no power to rule a moderate one
  out; the honest statement is that this dataset cannot resolve it. A
  numerically larger effect in the Slow-first group (147 vs 104 ms) is well
  inside that uncertainty.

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
- One subject, H21, sits at −239 ms under Slow, running opposite to the group
  (right *slower*), which pulls the group mean toward zero.

**Interpretation.**

- Subjects did not prefer a side, were not more accurate on one, and are not
  reliably faster with one hand once the motor baseline accounts for the
  hand. The two-alternative design is balanced in every way that would bias
  a choice analysis.
- A residual ~10 ms remains, and the bound cannot exclude it. It is small
  relative to the Fast/Slow effect (127 ms) and common to both conditions,
  so it cannot generate that effect — but lateralised motor preparation is
  measured directly in the MEG analyses, and a ~10 ms per-hand offset is
  worth carrying there.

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
logged `nProb`. They are kept as the record of the preprint's method; TDMS
ingestion does not parse `nProb`, and the implemented classification reads no
`nProb`; recorded labels (`e`/`a`/`m`) are preserved verbatim and inferred
classes for random (`x`) trials come from the `sTokenDirs` design profile.

**Result.** Real dataset counts (32 subjects, 16,324 started-and-chosen
trials):

| Class | Implemented | Preprint |
| :--- | ---: | ---: |
| Easy | 4,098 (25.1%) | 26% |
| Ambiguous | 3,483 (21.3%) | 22% |
| Misleading | 1,718 (10.5%) | 11% |
| Unclassified | 7,025 (43.0%) | ~41% |

Random (`x`) trials, inferred: 2,244 easy, 1,831 ambiguous, **0 misleading**
(every misleading trial carries a recorded `'m'` label, and the `SP11` branch
never fires on random trials).

Mean decision time by class and frame (28-subject list, matching the
preprint's exclusions):

| Classification | Easy | Ambiguous | Misleading | Amb − Mis |
| :--- | ---: | ---: | ---: | ---: |
| Design frame, `'x'` only (implemented) | 1023.8 | 1415.2 | 1336.2 | +5.09 |
| Recorded labels only | 971.8 | 1400.4 | 1336.2 | +3.31 |
| Chosen frame, all trials (our recomputation) | 1037.1 | 1399.4 | 1563.6 | −5.18 |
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
  condition ηp² = .51 (`p = 3.0e-6`), difficulty ηp² = .90 (`ε = 0.86`,
  `p_gg = 9.8e-28`). **These are the log-scale effects**, the scale the
  interaction is judged on below; on raw milliseconds they are .50
  (`p = 3.6e-6`) and .86 (`ε = 0.72`, `p_gg = 5.8e-20`). For every effect with
  more than one numerator degree of freedom (`trial_class` and
  `condition_x_trial_class`), `conditionclassstats` reports Greenhouse–Geisser
  sphericity corrections (`gg_epsilon` and `p_gg`), and `p_gg` with `ε` are
  quoted below.
- Decision time is **non-monotonic in difficulty**: ambiguous is the slowest
  class, slower than misleading by 63 ms (Fast) and 91 ms (Slow), even though
  misleading is by far the least accurate. Time-to-decide and
  probability-correct come apart — pursued under "Decision time by trial
  class," below.
- The interaction depends entirely on the scale it is tested on, and only one
  scale asks the right question:

| Interaction tested on | F(2, 62) | ε | p_gg | ηp² |
| :--- | ---: | ---: | ---: | ---: |
| decision time in ms | 1.20 | 0.92 | .305 | **.037** |
| **log decision time** | 0.06 | 0.96 | .932 | **.0021** |

- Condition shifts decision time by a *factor*, not by a constant (see "Fast
  vs. Slow stretches decision time proportionally," below), so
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
- **Accuracy shows no condition effect** (`F(1, 31) = 1.32`, ηp² = .04,
  p = .26), and no interaction (`F(2, 62) = 1.94`, ηp² = .06, ε = 0.62,
  `p_gg = .170`). Difficulty dominates it (`F(2, 62) = 602.4`, ηp² = .95,
  ε = 0.69, `p_gg = 3.0e-29`), as designed: easy ≈ 0.99, ambiguous ≈ 0.77,
  misleading ≈ 0.37.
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
  quality are separable knobs, which licenses treating condition rate scaling
  and trial-class shape changes as distinct effects rather than one effect
  seen twice.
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
  delay-versus-stretch-versus-shape protocol on the condition and trial-class
  contrasts. The stretch row is a non-rejection and must be quoted as the bound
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

- A ratio depends on where zero sits. The origin here is decision onset with
  non-decision time subtracted out — the theoretically meaningful zero for a
  deliberation-rate claim, not an arbitrary one.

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

- Applying the same geometry tests to each contrast (fixed delay, proportional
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

**Against the published result.**

- The preprint, using a response-confounded classification (see
  "Trial-classification reference frame," above), found no significant
  difference between ambiguous and misleading (t = −1.84, p = .077).
- Under the corrected design-frame classification the difference is solid:
  **misleading is reliably faster than ambiguous** (t = 5.36,
  p = 7.7e-6 on the full-sample mean; `groupstats`). Mechanism and the 28-subject
  frame-by-frame comparison: "Trial-classification reference frame," above.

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

| Class | Mean SPD | 95% CI |
| :--- | ---: | ---: |
| Easy | 0.792 | RERUN to RERUN |
| Ambiguous | 0.664 | RERUN to RERUN |
| Misleading | 0.647 | RERUN to RERUN |

95% CI: Student-t interval of the mean across participants (`df = n − 1`). Each `RERUN`
is the bound printed by `scripts/verify/verify_act2_doc.py` on the rerun derivatives.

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
- A third independent line pointing at the same mechanism as the model
  comparison and the Fast/Slow proportional stretch — this time from
  confidence-at-commitment rather than timing.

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
  between them attributable to the scale rather than to the sample:
  `primary_analysis_eligible` trials with a commitment after the first token
  (`decision_token_index > 0`). A pre-first-token commitment has no sensory
  evidence to score.
- Trial-level OLS per subject against decision time in seconds. The raw success
  probability is deliberately not fitted: it is bounded at 1 and compresses
  exactly where late commitments sit, which flattens the contrast instead of
  testing it. Both reported scales are log-odds, so their slopes are
  comparable.
- Binning is 200 ms. Binned profiles retain every bin held by at least half the
  cohort for display (`DISPLAY_BIN_SUBJECT_FRACTION = 0.5`), while the
  linearity omnibus requires 90% (`TEST_BIN_SUBJECT_FRACTION = 0.9`). The two
  rules differ on purpose: the omnibus needs a complete profile from every
  subject it tests, and the 50% rule keeps 14 bins but only 10 of 32
  subjects — those with unusually wide decision-time distributions. The
  90% rule tests ten bins spanning 0.5–2.3 s, holding 92% of trials, on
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
  it; the model comparison never depended on this diagnostic.
- A model-free criterion plot is interpretable only once the evidence scale
  accounts for the evidence still to come. Neither scale available here does
  so cleanly, which is the honest limit of the diagnostic.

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
  positive-only. The 0-3 level holds 12 trials across 7 subjects in the whole
  dataset and is omitted from contrasts because sparse cells are excluded from
  tests.
- **At a fixed level, class still decides the trial** — a within-subject
  comparison in both clusters that hold one (`class_contrast_at_level`,
  `class_omnibus_at_level` with Greenhouse–Geisser `gg_epsilon`/`p_gg`, n = 32):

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

  `unclassified` gives −119.7 ms and **+0.110** accuracy over 0.61 → 0.81.
- **Neither coefficient differs Fast vs. Slow, and both nulls are bounded.**
  Decision-time slope Δ = +1.5 ms per unit, excluding anything above 27.5
  against a slope of 270; accuracy slope Δ = −0.064, bound 0.238 against 2.39.

**Interpretation.**

- **This analysis does not license a "continuous evidence" claim.** A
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
  specification," below. Fits use deterministic seeds across all fourteen
  models.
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
| `urgency_free_tau` | **+0.264** | [+0.197, +0.331] | 4.1e-9 | 30/32 |
| `urgency` | **+0.246** | [+0.182, +0.309] | 6.9e-9 | 30/32 |
| `urgency_variability` | **+0.245** | [+0.182, +0.309] | 7.0e-9 | 30/32 |
| `additive_urgency` | **+0.238** | [+0.181, +0.295] | 1.25e-9 | 31/32 |
| `collapsing` | **+0.177** | [+0.141, +0.213] | 3.2e-11 | 31/32 |
| `ddm_variability` | +0.002 | [−0.002, +0.006] | .26 | 13/32 |
| `filtered_fixed` | −0.090 | [−0.109, −0.071] | 7.3e-11 | 1/32 |
| `urgency_free_tau_logodds` | +0.217 | [+0.153, +0.281] | 8.7e-8 | 29/32 |
| `urgency_logodds` | +0.212 | [+0.148, +0.275] | 1.2e-7 | 29/32 |
| `additive_urgency_logodds` | +0.199 | [+0.142, +0.257] | 6.3e-8 | 29/32 |
| `collapsing_logodds` | +0.167 | [+0.125, +0.210] | 4.8e-9 | 29/32 |
| `ddm_logodds` | +0.014 | [−0.0001, +0.0291] | .052 | 18/32 |
| `filtered_fixed_logodds` | −0.066 | [−0.083, −0.049] | 7.9e-9 | 4/32 |

- **The evidence is the token lead, under urgency.** Each model's token-lead
  version against its log-odds version, held out (`ssmheldoutpairwise`,
  positive favours the token lead): `urgency` +0.034 [+0.024, +0.044],
  p = 6.9e-8, `urgency_free_tau` +0.047 [+0.034, +0.059], p = 1.6e-8, and
  `additive_urgency` +0.039 [+0.027, +0.050], p = 7.7e-8, each in 32 of 32
  subjects. Without urgency the evidence scale is not settled: `collapsing`
  +0.009 (p = .053, 20 of 32), `ddm` −0.014 (p = .052, 14 of 32) and
  `filtered_fixed` −0.024 (p = .024, 12 of 32).

- The time-dependent accounts are therefore all real, and **the direct
  contrast separates urgency from the collapsing threshold**: urgency beats it
  out of sample by +0.069 per-trial log-likelihood, 95% CI [+0.039, +0.100],
  t(31) = 4.64, p = 6.0e-5, in 28 of 32 subjects (`ssmheldoutpairwise`). This
  is the comparison that matters, because a collapsing threshold can mimic a
  declining behavioral criterion just as well as urgency gating can.
- **Among the urgency models the differences are small**
  (`ssmheldoutpairwise`, `condition = all`, per-trial held-out
  log-likelihood, positive favours the first model):

| Contrast | Δ per-trial LL | 95% CI | t(31) | p | dz | subjects favouring |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| urgency − collapsing | **+0.069** | [+0.039, +0.100] | 4.64 | 6.0e-5 | 0.82 | 28/32 |
| additive − collapsing | **+0.061** | [+0.035, +0.087] | 4.79 | 3.9e-5 | 0.85 | 25/32 |
| urgency − additive | +0.008 | [−0.009, +0.025] | 0.93 | .36 | 0.16 | 24/32 |
| `urgency_free_tau` − urgency | **+0.018** | [+0.012, +0.025] | 5.71 | 2.8e-6 | 1.01 | 28/32 |
| `urgency_free_tau` − additive | +0.026 | [+0.009, +0.043] | 3.07 | .0044 | 0.54 | 28/32 |
| `urgency_variability` − urgency | −0.0002 | [−0.0008, +0.0003] | −0.95 | .35 | −0.17 | 15/32 |
| `ddm_variability` − `ddm` | +0.002 | [−0.002, +0.006] | 1.14 | .26 | 0.20 | 13/32 |

  The pairwise means are exactly additive (urgency − collapsing plus
  collapsing − `ddm` equals urgency − `ddm`, to the last digit), so they are
  arithmetic on the candidate-versus-`ddm` means above. Their intervals and
  p-values are separately estimated and so are not redundant as tests, but
  they are not independent evidence: fourteen models yield thirteen
  independent held-out differences, not the 91 pairs in the table.
- **These margins are group effects, not per-subject constants.** The
  urgency-minus-collapsing difference ranges from −0.182 to +0.202 across
  subjects, and absolute held-out fit varies about seven-fold (−1.288 to
  −0.194 per trial for `urgency`). The ordering is consistent — 25 to 31 of 32
  subjects in every contrast against `ddm` or `collapsing` — but no individual
  subject's margin is a measurement, for the same reason the fitted urgency
  parameters are not (below).
- **Additive against multiplicative urgency.** `additive_urgency` and
  `urgency` share the filtered evidence and differ only in how urgency
  combines with it: added, a threshold falling linearly with time;
  multiplied, a threshold falling as `1 / (t + onset)`. Their held-out
  contrast is the test between the two (see "Model specification"), and it
  does not separate them: +0.008 per trial, p = .36.
- **Trial-to-trial variability adds nothing.** `ddm_variability` and
  `urgency_variability` fit no better than the models they extend, held out
  (p = .26 and .35) or in sample (`ddm_variability` ΔBIC +11.1 against `ddm`;
  `urgency_variability` −227.4 against `urgency`'s −239.6).
- **Model selection and parameter recovery are tested in the region the fits
  actually occupy** (`ssmparameterrecoverystats`, `ssmmodelrecoverystats`).
  Truths are drawn from the accepted condition-specific fits, with three starts
  (`FIT_N_STARTS = 3`), matching every other fitting stage, and each synthetic
  dataset is the source cell's own design: one simulated decision per real
  trial, on that trial's token path, under the 8 s fit horizon. A truth with a
  parameter at a nested limit (`collapse_rate`, `additive_scale`,
  `start_fraction` or `nondecision_spread_s` at 0, `filter_tau_s` at its upper
  limit) generates data from a simpler model in the set, so the recovery tables
  are reported for all truths and again without those (`truth_subset`). Model
  selection is by BIC and by AIC (`criterion`); the main comparison itself uses
  held-out scores.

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
  `ssmrobustnessstats`). Three configurations vary the fitting settings: a
  20 ms solver grid (`solver_20ms`), doubled upper limits for urgency scale,
  urgency onset, collapse rate, starting threshold (`bound`), drift scale and
  leak gain (`expanded_bounds`), and an extra delay allowed down to −0.3 s
  (`nondecision_below_zero`). In every configuration `urgency_free_tau` has
  the most negative mean ΔBIC (−252.5 to −274.5), the urgency models stay
  ahead of `collapsing`, and `collapsing` stays ahead of `ddm`; each log-odds
  model stays behind its token-lead version under urgency. `expanded_bounds`
  did not change the ranking, although many urgency-scale and onset estimates
  sat near the original upper limit.
- **Non-decision time sits at its lower limit.** In the production fits
  `nondecision_s` is at its lower limit of 0 in 27 to 32 of the 32 pooled
  cells of every model, and in all 32 for the four urgency models and
  `collapsing` (`ssmboundaryaudit`). Decision time is already corrected by each
  subject's simple RT for the responding hand, so `nondecision_s` is the
  residual delay beyond that correction. When it may go below zero
  (`nondecision_below_zero`), the fitted value moves to a median of −0.07 to
  −0.12 s across the other thirteen models (−0.16 s for
  `urgency_variability`), while the model ranking is unchanged: mean ΔBIC
  against `ddm` reaches −274.5 for `urgency_free_tau`, −272.1 for `urgency`,
  −260.3 for `urgency_variability`, −257.2 for `additive_urgency`, and −193.8
  for `collapsing` (30 to 31 of 32 subjects favouring each), so the urgency
  models stay ahead of `collapsing`, and `collapsing` ahead of `ddm`.
- **Censoring at the limit attenuates the Fast/Slow urgency contrast rather
  than creating it.** The obvious objection to the `urgency_scale` condition
  contrast is that estimates pinned at the upper limit manufacture it.
  Relaxing the limit makes it **larger**, not smaller: Fast-minus-Slow goes
  from −0.0964 s (t(31) = −2.27, p = .0303) in the main fit
  (`ssmcomparisonstats`) to −0.182 s (t(31) = −2.63, p = .0131) under
  `expanded_bounds`, where no cell is censored (`ssmrobustnessstats`,
  `analysis = ssm_robustness_parameter_contrast`, computed for
  `model == "urgency"`). This bounds the censoring objection, and
  the recovery result corroborates it: with `urgency_scale` recovering at
  r = 0.93 in the fitted region, a subject's estimate is a measurement of that
  subject, so the contrast is a contrast between measured values.
- **The multiplicative urgency models are the only ones that reproduce the
  error-RT distribution.** Selection says which model predicts best; it does
  not say whether any of them fits. Observed minus predicted decision time in
  seconds, subject-averaged (`ssmdistributioncheckstats`, `condition = all`,
  `trial_class = all`; negative means the model is too slow):

| Model | correct q10 | correct q50 | correct q90 | error q10 | error q50 | error q90 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `urgency` | −0.025 | −0.006 | +0.040 | +0.081 | +0.036 | −0.038 |
| `urgency_free_tau` | −0.029 | −0.022 | +0.045 | +0.077 | +0.031 | −0.020 |
| `urgency_variability` | −0.025 | −0.005 | +0.042 | +0.083 | +0.038 | −0.035 |
| `additive_urgency` | +0.022 | −0.023 | +0.005 | +0.159 | +0.009 | −0.064 |
| `collapsing` | +0.007 | +0.036 | −0.074 | +0.162 | +0.166 | −0.156 |
| `ddm` | +0.113 | +0.020 | **−0.497** | **+0.378** | **+0.319** | −0.331 |
| `ddm_variability` | +0.104 | +0.020 | −0.473 | +0.367 | +0.320 | −0.303 |
| `filtered_fixed` | +0.228 | +0.082 | −0.505 | **+0.559** | **+0.502** | −0.184 |
| `urgency_logodds` | −0.037 | −0.022 | +0.063 | +0.114 | +0.076 | +0.049 |
| `urgency_free_tau_logodds` | −0.041 | −0.028 | +0.068 | +0.108 | +0.076 | +0.057 |
| `additive_urgency_logodds` | +0.008 | −0.040 | +0.031 | +0.208 | +0.058 | +0.009 |
| `collapsing_logodds` | −0.006 | +0.011 | −0.037 | +0.174 | +0.198 | 0.000 |
| `ddm_logodds` | +0.109 | −0.008 | −0.325 | +0.400 | +0.338 | −0.131 |
| `filtered_fixed_logodds` | +0.221 | +0.031 | −0.328 | +0.575 | +0.503 | −0.053 |

  The fixed threshold fails **qualitatively**, not marginally: it overshoots
  the 90th correct percentile by 497 ms and misses the fast errors by 378 ms.
  The three multiplicative urgency models are within 85 ms everywhere and
  within 22 ms at the correct median; `additive_urgency` matches the correct
  distribution as closely but misses the fast errors by 159 ms. With the log
  odds as evidence, multiplicative urgency still tracks the correct
  distribution (within 68 ms) but misses the fast errors by up to 114 ms. This is an
  absolute-fit argument and is stronger than the BIC table, because it does
  not depend on the model set being complete.

**Fast vs. Slow urgency parameters.**

- Paired Fast-minus-Slow contrasts across all four parameters of the
  token-lead multiplicative urgency model (`ssmcomparison`,
  `ssmcomparisonstats`, `analysis = ssm_urgency_condition_contrast`,
  `model = urgency`, n = 32):

| Parameter | Δ (Fast − Slow) | 95% CI | t(31) | p | Equivalence bound |
| :--- | ---: | :--- | ---: | ---: | ---: |
| `drift_scale` | **+0.0290** | [+0.0174, +0.0405] | 5.12 | 1.5e-5 | 0.0385 |
| `urgency_scale` | **−0.0964 s** | [−0.1830, −0.0098] | −2.27 | .0303 | 0.1684 s |
| `urgency_onset_s` | +0.0049 s | [−0.1148, +0.1245] | 0.08 | .9345 | 0.1043 s |
| `nondecision_s` | +0.000024 s | [−0.00150, +0.00155] | 0.03 | .9751 | 0.00129 s |

- Lower `urgency_scale` means faster-rising urgency (it is threshold ÷ urgency
  slope), so a negative Fast-minus-Slow contrast indicates faster urgency
  growth under time pressure. The speed manipulation acts on `drift_scale` and
  `urgency_scale`, while `urgency_onset_s` and the residual `nondecision_s`
  show bounded nulls (`|Δ| < 0.1043 s` and `|Δ| < 0.00129 s`).
- Upper-limit censoring on `urgency_scale` is asymmetric in the direction of
  the effect: 5 cells in Fast vs. 9 in Slow sit within 1% of the upper limit
  (`ssmboundaryaudit`, `model = urgency`). As noted above, relaxing the upper
  limits (`expanded_bounds`) eliminates censoring and enlarges the contrast
  from −0.0964 to −0.182 s (p = .0131).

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
  (`ssmparameterrecoverystats`).

  Two cautions stand. Each correlation is
  estimated from **12 recovery cases**, so the intervals are wide enough that
  the parameters should not be ranked against one another by r. And
  `boundary_rate` is 0.08–0.83, because truths drawn from real fits inherit
  fits that sit at a range limit — a subject whose `urgency_scale` is pinned
  at 2.0 is still censored.
- **Not identified: `urgency_free_tau` against `urgency`.** Its own
  simulations select it in 4 of 12 cases and `urgency` in 3, so its lead over
  `urgency` in the real data (+0.018 per trial held out) is a better fit, not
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
  estimated from it. In addition, PyDDM's `Solution.sample` places simulated
  decision times half a time bin (5 ms at `dt = 0.01 s`) later than
  `LossLikelihood` assumes (nearest-bin rounding), which adds to the upward
  bias of recovered `nondecision_s` when the true value lies away from zero
  (whereas fits of the urgency-family models sit near the zero lower limit,
  where boundary censoring and PyDDM's 10 ms non-decision step dominate). What
  is fitted is the residual after motor correction, which sits at its lower
  limit ("Non-decision time sits at its lower limit," above), so no individual
  non-decision estimate should be read.
- **Not identified: that the time dependence is multiplicative.**
  `urgency`, `additive_urgency` and `collapsing` all implement a criterion
  that falls with time. The held-out contrasts prefer the multiplicative form
  to the collapsing threshold, but not to additive urgency (+0.008 per trial,
  p = .36), so "urgency-like time dependence" is what the data establish, not
  "a growing urgency signal multiplying a leaky evidence trace." The
  first-order criterion in the criterion-scale analysis points the same way: in
  simulation, only the models whose threshold falls with time produce its
  decline, and the model that commits at a fixed chance of winning produces a
  rise (+0.075 per s; "The reversal follows from the finite horizon," above).
- **Not addressed: reward-rate optimality.** Verified payoff, error and
  timeout penalties, and the complete inter-trial timing were never
  established from the acquisition material, so no optimality claim is made.
  The remaining-token schedule is in the task log (`tTime`, every token's
  time): after the press the tokens jump every 20 ms in Fast blocks and every
  170 ms in Slow blocks, and the trial ends 143 ms and 1,024 ms after the
  press (medians, all 16,324 trials). This is an omission by decision, not an oversight;
  it should not be added without that material found and documented.

**Interpretation.**

- The mechanistic comparison converges with the two model-free results that
  point the same way: the proportional Fast/Slow stretch, which bounded
  integration with a moved threshold does not produce, and the
  confidence-at-commitment pattern (SPD at decision). Three independent routes,
  one conclusion — **the commitment policy on this task is time-dependent, and
  urgency fits better than a collapsing threshold.** Whether urgency
  multiplies or adds to the evidence is not resolved by these data.
- What this does *not* license is a claim that subjects behave optimally: the
  missing reward specification makes that unaskable. How fast a given
  subject's urgency grows *is* readable — `urgency_scale` recovers at
  r = 0.928 in the fitted region — except where an estimate is censored
  at its range limit.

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
(`posterror`, `posterrorstats`).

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
  and negative in 23 of 32 subjects (`choicehistory`, `choicehistorystats`).

**Interpretation.** Both effects are alternation, not perseveration: an error
makes a switch more likely, and side alternates slightly overall. The
autocorrelation is a group tendency rather than a strategy every subject shows,
and at −0.029 it is far too small to confound the condition contrasts, which is
the reason it is measured.

### Individual differences are one speed axis, and the Fast/Slow adjustment is not on it

**Result.**

- The log-odds slope (`criterion_slope_log_odds_per_second`) is the slope of
  the exact log odds of SPD against decision time, from the criterion-scale
  comparison.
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
  the two evidence scales of the criterion-scale analysis, fitted on the same
  trials; across subjects they order the cohort similarly but far from
  identically (ρ = +0.469).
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
  different scales. It is not evidence that the two are interchangeable: the
  criterion-scale comparison shows their *group* slopes differ in sign, and at
  r = +0.558 they do not rank subjects interchangeably either.
- **The Fast/Slow adjustment being unrelated to everything else is the useful
  null here.** The manipulation the timing and sequential-sampling analyses
  test is an independent trait in this cohort: how much a subject speeds up
  under time pressure is not predictable from how fast, how accurate, or how
  steep they are. That is what makes the Fast/Slow contrast a manipulation
  rather than another expression of the speed axis — and it is why the
  Fast/Slow condition effect cannot be re-described as a between-subject
  difference.
- **This is a correlational description of 32 subjects and should be read as
  one.** At this n the individual coefficients are imprecisely estimated, the
  tests are uncorrected, and all six involve one of two correlated variables,
  so their apparent agreement is partly arithmetic. The claim the document
  rests on is the qualitative one — a single axis, with the SAT adjustment off
  it — not any particular r.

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
  ηp² = .04, `p=.26`). **The speed manipulation changed decision time
  without changing accuracy.**
- **The motor baseline is estimated per response side.** The preprint
  subtracts one pooled RT latency per subject. Here each trial is corrected
  with the simple-RT baseline for the hand that answered it
  (`calculate_motor_baseline_by_side` in `meg_tokens/behavior/features.py`,
  averaged over RT runs per side; a hand with no usable RT response falls back
  to the pooled value). Both `dt_ms` and the commitment time used to count
  tokens for `spd` apply this per-hand baseline. In `summary`, each subject's
  reported `motor_baseline_ms` is the mean across `primary_analysis_eligible`
  task trials.
- **Trial classification uses the correct-target design frame** instead of the
  recorded chosen-target `nProb`. TDMS ingestion does not parse `nProb`, and
  classification reads no `nProb`; recorded labels (`e`/`a`/`m`) are preserved
  verbatim and inferred classes for random (`x`) trials come from the
  `sTokenDirs` design profile. This is the deviation that turns the
  published ambiguous-vs-misleading null into a reliable difference; mechanism
  and evidence in "Trial-classification reference frame," above.

## Sequential-sampling method and provenance: the Thura et al. (2012) mechanistic test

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
   they are held at `log(255)` (`MAX_LOG_ODDS`), the largest finite value
   before the outcome is decided (7 tokens to none, 8 to come). Equations,
   parameters, ranges and fit settings are those of the base model.
   `filtered_fixed_logodds` commits when the low-pass filtered chance of
   winning reaches a fixed level, the rule a falling token-lead criterion
   cannot rule out; `urgency_logodds` against it is the urgency test on
   that input. The variability models have no log-odds version: their
   variability terms were not recovered on the lead.

Shared conventions: decision time runs from the go cue, the first token jumps
about 214 ms after it and the rest every 200 ms; after the 15th token the
evidence holds its last value; PyDDM absorbing finite-grid first passage
(`dt=0.01`, `dx=0.01`, no separate overshoot correction) over one 8 s horizon
for every fit, held-out score, simulation and prediction (the longest decision
time is shorter; a decision time within one solver step of it is an error);
predicted decision-time quantiles (`_density_quantiles`) evaluate the
cumulative first-passage density at bin centres, matching PyDDM's
`LossLikelihood` nearest-bin rounding (while `ssmtimecourse`'s observed
decision-time histogram and `ssmtrialpredictions`'s criterion and decision
variable, evaluated at `floor((rt − delay) / dt)`, retain the left-edge time
convention — half a bin, 5 ms at `dt = 0.01 s`, from the bin-centre quantiles
— matching the convention consumed by downstream MEG analyses in
`ssmtrialpredictions`); 2% uniform contaminant/lapse mixture
over that horizon; hand-specific motor-corrected nondecision time per subject
x condition x model; the canonical `primary_analysis_eligible` trial set;
maximum-likelihood fitting with three seeded starts (`FIT_N_STARTS = 3`) across
every fitting stage (production fits, held-out training folds, robustness
refits, and recovery), finite-difference Hessian SEs on final fits (steps of 1%
of each parameter's range, at least three solver steps for `nondecision_s`;
parameters at a range limit, or too close to one for the difference stencil,
are held at their estimate and get no SE). The filter time constant, solver
step and parameter ranges are passed to every fit as `FitSettings`; a
robustness refit changes them there, and `robustness_statistics` computes the
Fast − Slow parameter contrast for `model == "urgency"` only.

The comparison is not an optimality test unless reward values,
movement/nondecision timing, and intertrial timing are verified from the
acquisition/task specification. Those inputs are not part of the current
trial-feature contract, so no reward-rate claim is made by default.

### Scope and outputs

**Scope.** Production fit (32 subjects x 3 conditions x 14 models), held-out
three-fold evaluation, robustness refits in three configurations
(`solver_20ms`, `expanded_bounds`, `nondecision_below_zero`), parameter and
model recovery (12 repetitions), and fitted-distribution checks, all using
three seeded starts (`FIT_N_STARTS = 3`). All 1,344 production fits and all
4,032 held-out cells converged, and the three robustness configurations give
4,032 rows. Workflow code lives in
`meg_tokens/workflows/sequential_sampling.py`, invoked through
`behavior ssm-fit`, `ssm-aggregate`, `ssm-evaluate`, `ssm-evaluate-aggregate`,
`ssm-robustness`, `ssm-robustness-aggregate`, `ssm-recovery`, and
`ssm-recovery-aggregate`. Each stage's sidecar records git and runtime
environment provenance.

**Outputs.** Group derivatives in `BIDS/derivatives/sub-group/beh/` (TSV with
JSON sidecars): `ssmcomparison`, `ssmcomparisonstats`, `ssmtimecourse`,
`ssmtrialpredictions`, `ssmdistributionchecks`, `ssmdistributioncheckstats`,
`ssmboundaryaudit`, `ssmheldout`, `ssmheldoutstats`, `ssmheldoutpairwise`,
`ssmrobustness`, `ssmrobustnessstats`, `ssmparameterrecovery`,
`ssmparameterrecoverystats`, `ssmmodelrecovery`, and `ssmmodelrecoverystats`.
Figure 1 and Supplementary Figure S2 are built from these derivatives and
`scripts/ssm_predictive_checks.py` by `scripts/figures/behavior_figure1.py` and
`scripts/figures/behavior_figures.py`.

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
