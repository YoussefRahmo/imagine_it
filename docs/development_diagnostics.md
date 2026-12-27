# Development-Only Preflight Diagnostics

**Dataset:** OpenNeuro ds004306 v1.0.1
**Scope:** Five fixed development sessions only; no H1, H2, confirmatory, or
synthetic-data analysis was run.
**Chance:** 1/3 for three-class balanced accuracy; 1/2 for baseline-versus-
stimulus discrimination.
**Evaluation:** Up to five class-balanced contiguous test blocks in recording
order, deterministic class-balanced training, five-trial gap, and 199
within-test-block label permutations. The saved JSON contains the exact
folds, scores, null draws, class sequences, and channel screen.

## Bottom line

The timeline correction confirms that no prior task overlaps the `[-0.5, 0)`
baseline, but the baseline-category control is **not clean at the group
level**. The participant-equal mean is 0.384 (chance 0.333), with a
participant bootstrap 95% interval of 0.355-0.407. The empirical
group-permutation null is 0.334 (5th-95th percentile 0.299-0.371); the
one-sided permutation p-value is 0.015. One session, sub-03/ses-03, is also
above its own 95th-percentile null.

The baseline-versus-stimulus control is weak in four sessions; only
sub-015/ses-01 exceeds 0.85. Trial order alone exceeds its session null in
sub-010/ses-01, although the group-level trial-order control is not elevated.
Previous-class and detrended-mean controls do not explain the group baseline
result. **The cause remains unresolved, so the H1 category search must remain
stopped.**

## Reproducible outputs

- [Full diagnostics JSON](./development_diagnostics/development_diagnostics.json)
- [Perception-trial timeline CSV](./development_diagnostics/perception_trial_timeline.csv)
- [sub-03/ses-03 ERP](./development_diagnostics/erp_sub-03_ses-03.png)
- [sub-010/ses-01 ERP](./development_diagnostics/erp_sub-010_ses-01.png)
- [sub-015/ses-01 ERP](./development_diagnostics/erp_sub-015_ses-01.png)
- [sub-015/ses-02 ERP](./development_diagnostics/erp_sub-015_ses-02.png)
- [sub-018/ses-01 ERP](./development_diagnostics/erp_sub-018_ses-01.png)

Re-run from the repository root with:

```powershell
.\.venv\Scripts\python.exe -m imagen_it.visual_imagery.development_diagnostics --repository-root .
```

The command is hard-coded to the five development sessions. It does not open
confirmatory files or run the category-decoding H1 search.

## 1. Trial sequence and predictability

The complete pictorial perception class and complexity sequences are
preserved, in trial order, in the JSON and CSV. Run-length summaries count
consecutive repeated classes; the second run column counts repeated
class-plus-complexity pairs. Neither shows long class blocks.

| Session | Class run lengths (run length: number of runs) | Class+complexity run lengths |
|---|---|---|
| sub-03/ses-03 | 1:71, 2:21, 3:7, 4:4 | 1:119, 2:9, 3:3, 4:1 |
| sub-010/ses-01 | 1:60, 2:29, 3:4, 4:5 | 1:119, 2:14, 3:1 |
| sub-015/ses-01 | 1:44, 2:15, 3:2, 4:3, 5:1, 6:2 | 1:85, 2:9, 3:2 |
| sub-015/ses-02 | 1:68, 2:15, 3:8, 5:3, 6:1, 7:1 | 1:116, 2:14, 3:2 |
| sub-018/ses-01 | 1:48, 2:11, 3:2, 4:2, 6:1 | 1:75, 2:6, 3:1 |

Each table below gives counts of **previous class → current class**, followed
by the chi-square test of independence. The class transitions do not show
strong first-order dependence in these small samples:

**sub-03/ses-03** — χ²(4)=3.49, p=.479

| Previous \ Current | flower | guitar | penguin |
|---|---:|---:|---:|
| flower | 16 | 14 | 20 |
| guitar | 20 | 16 | 14 |
| penguin | 14 | 20 | 15 |

**sub-010/ses-01** — χ²(4)=4.23, p=.376

| Previous \ Current | flower | guitar | penguin |
|---|---:|---:|---:|
| flower | 20 | 12 | 18 |
| guitar | 16 | 17 | 17 |
| penguin | 13 | 21 | 15 |

**sub-015/ses-01** — χ²(4)=2.78, p=.596

| Previous \ Current | flower | guitar | penguin |
|---|---:|---:|---:|
| flower | 14 | 13 | 8 |
| guitar | 11 | 14 | 13 |
| penguin | 10 | 11 | 14 |

**sub-015/ses-02** — χ²(4)=3.25, p=.517

| Previous \ Current | flower | guitar | penguin |
|---|---:|---:|---:|
| flower | 19 | 19 | 12 |
| guitar | 14 | 17 | 19 |
| penguin | 17 | 14 | 18 |

**sub-018/ses-01** — χ²(4)=8.20, p=.084

| Previous \ Current | flower | guitar | penguin |
|---|---:|---:|---:|
| flower | 14 | 13 | 7 |
| guitar | 12 | 4 | 12 |
| penguin | 7 | 12 | 8 |

Previous-complexity → current-class tests were, in session order,
χ²(4)=2.54, p=.638; χ²(4)=3.07, p=.546; χ²(4)=0.60, p=.964;
χ²(4)=9.18, p=.057; and χ²(4)=2.59, p=.629. The sub-015/ses-02 result is
near .05 but is not significant; these are unadjusted descriptive tests.

The corresponding previous-complexity → current-class counts are:

| Session / previous complexity | flower | guitar | penguin |
|---|---:|---:|---:|
| sub-03/ses-03 — c | 16 | 18 | 16 |
| sub-03/ses-03 — m | 20 | 13 | 18 |
| sub-03/ses-03 — s | 14 | 19 | 15 |
| sub-010/ses-01 — c | 16 | 15 | 19 |
| sub-010/ses-01 — m | 18 | 15 | 19 |
| sub-010/ses-01 — s | 15 | 20 | 12 |
| sub-015/ses-01 — c | 11 | 13 | 11 |
| sub-015/ses-01 — m | 11 | 14 | 12 |
| sub-015/ses-01 — s | 13 | 11 | 12 |
| sub-015/ses-02 — c | 16 | 13 | 21 |
| sub-015/ses-02 — m | 23 | 19 | 10 |
| sub-015/ses-02 — s | 11 | 18 | 18 |
| sub-018/ses-01 — c | 12 | 9 | 8 |
| sub-018/ses-01 — m | 11 | 12 | 7 |
| sub-018/ses-01 — s | 10 | 8 | 12 |

The event table contains no separate class-cue marker. Its task labels encode
the class at the task event, but the event table alone cannot establish which
visual cues participants saw before that marker.

## 2. What is in the pre-onset baseline?

All BIDS `duration` values are zero, so the timeline uses inferred task
durations from Wilson et al. (2023): 4 seconds for imagination, 3 seconds
for image/text perception, and 2 seconds for auditory perception. The parser
includes the auditory (`a`/`audio`) and orthographic (`t`/`text`) event-name
variants, not just pictorial events. The full predecessor event, modality,
class, inferred duration, and gap are in the CSV. Each perception row also
contains every BIDS marker from the preceding six seconds; the most recent
task event is tracked separately from an intervening rest marker.

| Session | Image predecessors | Text | Audio | Rest/other markers | Immediate predecessor end-gap min/median/max (s) | Events end <0.5 s before onset | Baseline overlap |
|---|---:|---:|---:|---:|---:|---:|---:|
| sub-03/ses-03 | 121 | 14 | 12 | 3 | 0.735 / 0.765 / 2.314 | 0 | 0 |
| sub-010/ses-01 | 121 | 12 | 14 | 3 | 0.733 / 0.766 / 2.319 | 0 | 0 |
| sub-015/ses-01 | 87 | 8 | 13 | 1 | 0.726 / 0.763 / 2.310 | 0 | 0 |
| sub-015/ses-02 | 120 | 16 | 12 | 2 | 0.729 / 0.766 / 2.313 | 0 | 0 |
| sub-018/ses-01 | 73 | 9 | 6 | 2 | 0.728 / 0.763 / 2.314 | 0 | 0 |

The closest preceding task end is at least about 0.726 seconds before the next
perception marker. Since baseline starts 0.5 seconds before that marker, it
begins at least about 0.226 seconds after the prior task is inferred to end.
Thus there is **no interval overlap**, but the short quiet gap does not rule
out lingering neural activity. Immediate non-task marker gaps use their
zero-valued BIDS duration; task-overlap checks instead examine every
preceding inferred task interval, including across an intervening rest
marker. This is an inferred timeline, not a measured stimulus-duration
column in BIDS.

## 3. Evoked response and event timing

Each figure pools all pictorial perception trials and plots the requested
posterior channels from -0.5 to +0.8 seconds. The lower panel subtracts each
trial/channel mean over `[-0.2,0)`; the upper panel is uncorrected. `Oz` is
not present in these cached channel lists. The strongest absolute corrected
deflection in the 80-250 ms interval is:

| Session | Corrected peak channel / latency / amplitude | Uncorrected peak channel / latency / amplitude |
|---|---|---|
| sub-03/ses-03 | O1 / 203 ms / +4.72 µV | O1 / 203 ms / +3.02 µV |
| sub-010/ses-01 | POz / 125 ms / -2.78 µV | POz / 125 ms / -3.40 µV |
| sub-015/ses-01 | POz / 141 ms / -4.17 µV | O2 / 109 ms / -5.42 µV |
| sub-015/ses-02 | O2 / 234 ms / +4.39 µV | O2 / 109 ms / -4.13 µV |
| sub-018/ses-01 | PO3 / 109 ms / -2.37 µV | PO3 / 109 ms / -2.69 µV |

These pooled responses fall in the expected early visual-response interval,
including sub-018. This argues against a gross onset shift, but a pooled ERP
does not prove that each trial has a clear response.

The [paper](https://doi.org/10.1038/s41597-023-02287-9) reports task
durations and task-onset event labels. The authors'
[conversion/epoching notebooks](https://github.com/hWils/Semantics-EEG-Perception-and-Imagination)
use `mne.events_from_annotations`; their perception epochs begin at the task
event and are cropped to three seconds.
The BIDS/FIF event alignment previously checked for these development
sessions is within one source sample. Neither the paper nor the accessible
processing code documents a photodiode measurement or a fixed screen/trigger
latency. The event marker is therefore the defensible onset; the ERP supports
its plausibility, but cannot prove the exact photon-onset time or exclude an
unrecorded pre-marker cue. No fixed offset correction is justified.

## 4. Baseline and sequence-only controls

All entries below are perception controls, not H1 category results. For
three-class scores, chance is 0.333. The EEG baseline model uses 124 channels
and 32 time samples from `[-0.5,0)`. Each control uses that session's same
class-balanced blocked folds and five-trial gap. Test counts are summed
across the held-out folds; each listed class has the same count. Three-class
nulls use 199 within-test-block label permutations and fixed out-of-fold
predictions. An interval outside a session's 5th-95th null is flagged in the
table; both high and low departures are shown. The paired binary control
uses separate contiguous pair folds, detailed below.

| Session | Trials (F/G/P) | Test trials/class; folds | Baseline EEG BA [null 5th-95th] | Linear order BA [null 5th-95th] | Previous pictorial class BA [null 5th-95th] | Detrended channel-mean BA [null 5th-95th] | Baseline vs stimulus BA |
|---|---|---|---|---|---|---|---:|
| sub-03/ses-03 | 50/50/50 | 39; 5 | **.403 [.271,.394] high** | .300 [.308,.367] low | .345 [.262,.400] | .277 [.260,.405] | .767 |
| sub-010/ses-01 | 50/50/50 | 33; 5 | .384 [.257,.411] | **.378 [.300,.367] high** | .333 [.259,.406] | .310 [.260,.406] | .803 |
| sub-015/ses-01 | 35/39/35 | 23; 3 | .409 [.242,.435] | .375 [.290,.389] | .306 [.238,.435] | .409 [.234,.438] | **.940** |
| sub-015/ses-02 | 50/50/50 | 37; 5 | .269 [.257,.412] | .333 [.304,.356] | .350 [.259,.393] | **.246 [.254,.405] low** | .847 |
| sub-018/ses-01 | 34/29/27 | 24; 3 | .411 [.256,.426] | .317 [.286,.381] | .297 [.237,.432] | .290 [.258,.414] | .550 |

The previous-pictorial-complexity BA values were .342, .321, .335, .350,
and .333 in the same session order; each fell within its own 5th-95th null.
The previous *annotated task's* class (any modality) scored .273, .357,
.286, .360, and .275; only sub-03/ses-03 was below its null interval. The
combined sequence-only model (linear trial order plus previous annotated
class) scored .250, .376, .274, .309, and .313; only sub-03/ses-03 was below
its null interval [.278,.381]. These controls do not show a consistent
positive prior-class effect.

The per-session null intervals for these additional sequence controls are:

| Session | Previous pictorial complexity BA [null 5th-95th] | Previous annotated task class BA [null 5th-95th] | Combined order + previous class BA [null 5th-95th] |
|---|---|---|---|
| sub-03/ses-03 | .342 [.279,.396] | .273 [.280,.401] | .250 [.278,.381] low |
| sub-010/ses-01 | .321 [.257,.413] | .357 [.239,.414] | .376 [.271,.395] |
| sub-015/ses-01 | .335 [.250,.429] | .286 [.250,.433] | .274 [.271,.405] |
| sub-015/ses-02 | .350 [.264,.410] | .360 [.278,.398] | .309 [.287,.382] |
| sub-018/ses-01 | .333 [.238,.433] | .275 [.243,.427] | .313 [.254,.419] |

The baseline-versus-stimulus column is a separate binary perception control:
chance is 0.5; it uses five contiguous pair-block folds, a five-pair gap,
and all available paired trials (150, 150, 109, 150, and 90 respectively).
It is not a three-class result.

The linear trial-order-only control for sub-010/ses-01 is above its own
95th-percentile null (.378 vs .367; permutation p=.025). This is a
session-specific warning that recording order may carry class information,
even though adjacent class-transition tests and the participant-level
trial-order control are not significant.

### Group summaries

Participant means weight both sub-015 sessions equally within that
participant, then weight the four participants equally. Bootstrap intervals
use 10,000 participant resamples (seed 42); each group-null replicate draws
independently from each session's 199 null scores, averages sessions within
participant, then averages participants.

| Control | Participant mean [95% bootstrap CI] | Group permutation-null mean [5th-95th] | Upper-tail permutation p |
|---|---|---|---:|
| Baseline EEG 3-class | **.384 [.355,.407]** | .334 [.299,.371] | **.015** |
| Linear trial order only | .337 [.309,.366] | .333 [.314,.353] | .365 |
| Previous pictorial class only | .326 [.306,.341] | .333 [.293,.374] | .635 |
| Previous pictorial complexity only | .335 [.326,.342] | .334 [.295,.376] | .485 |
| Previous annotated task class only | .307 [.274,.340] | .333 [.292,.372] | .870 |
| Combined order + previous class | .308 [.266,.355] | .331 [.299,.362] | .900 |
| Detrended channel means | .301 [.284,.318] | .334 [.294,.373] | .925 |

The baseline EEG participant scores are sub-03=.403, sub-010=.384,
sub-015=.339 (mean of two sessions), and sub-018=.411. A one-sided
participant t-test against 1/3 gives p=.026; the group permutation test gives
p=.015. These small-development-sample results are diagnostic and do not
establish a cause. The null mean is close to 1/3, so the elevated observed
baseline score is not explained by a depressed permutation null.

For the binary positive control, participant means are sub-03=.767,
sub-010=.803, sub-015=.893, and sub-018=.550. The equal-weight group mean is
.753 (participant bootstrap 95% CI .613-.862), below the proposed .85
threshold.

At 50 trials per class, the nominal chance-level standard error for balanced
accuracy under an independent-binomial approximation is about 6.7
percentage points; a rough 95% margin is about 13.1 points. The exact held-out
counts are smaller in three sessions as shown above, and temporal dependence
can make this approximation optimistic.

## 5. sub-018 signal-quality check

The baseline-versus-stimulus score is 0.550 (chance 0.5), below the proposed
0.85 positive-control threshold. The available metadata do not reveal a
simple channel or timing failure:

- Baseline RMS is 7.37 µV; early stimulus RMS is 8.59 µV (ratio 1.16).
- Median channel baseline SD is 6.35 µV; none of 124 channels was below
  0.1x or above 5x the median under the relative screen.
- The BIDS channel table lists 128 rows as `good`; the derivative FIF has no
  marked bad channels and no `BAD`/`EDGE` annotations.
- The BIDS channel table has no interpolation-provenance field, and the FIF
  metadata do not establish whether channels had been interpolated. This
  cannot be inferred from the `good` status alone.
- BIDS sample/onset and FIF event alignment are consistent, and the pooled
  corrected ERP has a PO3 -2.37 µV peak at 109 ms.

Thus the low binary score is not explained by an identified flat/noisy
channel or gross event shift. Lower single-trial signal-to-noise or trial
variability is plausible but unproven. Under the proposed v2 gate,
sub-018/ses-01 would be excluded from category analyses because it fails the
binary sanity threshold, not because the channel audit proved the session
unusable.

## 6. Interpretation and supported changes

Most likely explanations, ordered by evidence:

1. **Unresolved pre-stimulus category predictability or finite-sample
   instability.** The participant-level baseline score exceeds its
   block-permutation group interval. The baseline-only classifier has many
   more features than trials, so overfitting/instability remains possible;
   however, the observed group score is outside the fixed-fold null. This
   must be resolved before interpreting H1.
2. **Some trial-order information.** The linear-time control is above null
   in sub-010/ses-01. Other previous-class controls and group-level
   sequence controls do not show a broad effect, so the size and source of
   this session-specific signal are uncertain.
3. **Possible residual activity after the previous task.** There is no
   baseline overlap, but the shortest inferred post-task gap before baseline
   is only about 0.23 s. The previous-class controls do not establish
   category-specific carry-over.
4. **Unmeasured cue/display latency.** ERP peaks are in a plausible visual
   interval and the event mapping is consistent, but there is no documented
   photodiode or screen-latency calibration. A small offset or an unrecorded
   pre-marker cue cannot be excluded.
5. **Sub-018's weak stimulus control.** It is not explained by an identified
   channel-quality or onset problem; lower trial-level signal quality is a
   hypothesis, not a finding.

No evidence supports shortening the baseline solely to prevent overlap: the
full timeline has zero overlaps. A separate short-baseline diagnostic did
not solve the baseline-category concern and increased sub-010's baseline
score. Keep the v1 event-marker onset and `[-0.5,0)` baseline for v2 rather
than selecting a different window by category accuracy. Preserve the locked
model family, candidate windows, and nested folds. Add a mandatory
sequence-only control beside future category scores; do not use it to
increase category accuracy.

## Locked v2 sanity gate and post-tag rerun

The thresholds were selected using development-only results, then locked in
[`analysis_plan_locked_v2.md`](./analysis_plan_locked_v2.md) and tagged as
`analysis-plan-v2` before this rerun. Advisor approval is pending. Development
results and the chosen thresholds are not an unbiased estimate of
performance; confirmatory participants remain unopened.

1. **Positive control (a):** baseline-versus-stimulus balanced accuracy
   must be at least 0.85 per session. This is an operational near-perfect
   separability threshold, deliberately well above the 0.5 task-label
   chance level; it is not a universal physiological constant.
2. **Baseline control (b):** three-class baseline balanced accuracy must be
   inside that session's 5th-95th percentile from 199 fixed-fold
   block-wise label permutations. This rejects both unusually high
   category information and unusually low scores inconsistent with the
   null.
3. **Sequence control (c):** the linear trial-order-only and combined
   order-plus-previous-annotated-class scores must each be inside their own
   session permutation interval. Prior pictorial class/complexity and
   detrended-channel-mean scores remain reported diagnostics.
4. A session failing (a) or (b) is excluded from H1/H2 before its category
   score is computed; a failure of (c) also blocks that session because
   predictable trial order can contaminate interpretation. Apply these
   rules identically to confirmatory sessions.
5. Development proceeds only if at least three of four development
   participants retain an eligible session, the group binary-control mean
   is at least 0.85, the baseline-category group score is inside its
   participant-level permutation interval, and both group sequence-only
   controls are inside their intervals. Confirmatory H1 is underpowered,
   not tested, if fewer than six confirmatory participants remain after
   session exclusions.

The post-tag rerun reproduced the expected outcomes: only sub-015/ses-01
passes all session checks; the participant-equal group binary mean is 0.753,
below 0.85; the baseline-category group mean is 0.384, above its
0.299-0.371 null interval; and only one of four development participants
retains an eligible session. Both group sequence-only controls are within
their null intervals. The overall v2 gate fails, so H1/H2 were not run.
The exact results and failure reasons are stored in
[`development_diagnostics/development_diagnostics.json`](./development_diagnostics/development_diagnostics.json)
and the default runner's `results/time_domain/development_sanity_checks.json`.
The runner exits nonzero on this statistical gate failure; its acknowledgment
option cannot bypass the failed gate.

## Short summary for slides

- **Found:** no baseline/task overlap; plausible early visual ERPs; baseline
  category decoding is elevated at group level; trial-order leakage appears
  in one session; sub-018 has a weak binary positive control without an
  identified channel/onset defect.
- **Changed:** keep the event-marker onset, baseline window, model families,
  and blocked folds; add fixed sequence-only controls and objective,
  participant-level pre-H1 gates.
- **Decision:** stop before H1/H2. One of four development participants
  remains eligible; the group binary and baseline-category gates fail.
- **Advisor approval needed:** the 0.85 binary threshold, session exclusions,
  group-level pass criteria, three-development/six-confirmatory minimums,
  and mandatory sequence controls.
