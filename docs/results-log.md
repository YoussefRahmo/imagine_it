# Results and Audit Log

## 2026-12-31 — Read-only audit of the locked ds004306 v2 sanity gate

**Scope:** inspect the locked development-only gate implementation, local
development event tables, preprocessed FIF headers, cache provenance, and
saved diagnostics. No confirmatory participant data were opened. No
alternative pipeline was run. The gate, locked plan, and saved gate outputs
were not changed during this audit.

**Repository commit:** `1f3e54ad30eab49533200fb339e0b7fe8c4f9b41`.

**Gate reproduction record:** command
`.\.venv\Scripts\python.exe -m imagen_it.visual_imagery.time_domain_analysis --repository-root .`
uses the locked `analysis-plan-v2`, split manifest
[`../configs/participant_split.json`](../configs/participant_split.json),
seed 42, and the configured 199 permutations. It completed the sanity
preflight, wrote
[`../results/time_domain/development_sanity_checks.json`](../results/time_domain/development_sanity_checks.json),
and exited 1 because the gate failed. It did not run H1/H2 or access
confirmatory data. The supporting diagnostics are
[`development_diagnostics/development_diagnostics.json`](./development_diagnostics/development_diagnostics.json)
and
[`development_diagnostics/perception_trial_timeline.csv`](./development_diagnostics/perception_trial_timeline.csv).
The stdout JSON was inspected but no separate console log file was saved.

### Gate result and participant/session accounting

There are four fixed development participants but five sessions because
`sub-015` has two sessions. The sessions are:

| Participant/session | Binary baseline-vs-stimulus BA | Baseline-category BA |
|---|---:|---:|
| sub-03/ses-03 | 0.767 | 0.403 |
| sub-010/ses-01 | 0.803 | 0.384 |
| sub-015/ses-01 | 0.940 | 0.409 |
| sub-015/ses-02 | 0.847 | 0.269 |
| sub-018/ses-01 | 0.550 | 0.411 |

“1/4 eligible participants” means one of the four fixed people—sub-015—had
at least one session pass every session-level check. Only
sub-015/ses-01 passed; sub-015/ses-02 failed the binary 0.85 threshold.
Eligibility is a participant count based on whether any session passes; it
is not a statement that only one participant had usable data.

For group scores, session scores are averaged equally within each
participant, then the four participant means are averaged equally. Thus the
group binary mean of 0.753 includes both sub-015 session scores, including
the failing ses-02 score. As required by v2, group sanity controls use all
sessions with valid sanity data before session exclusions. The baseline
category group score is 0.384; its group permutation interval is
0.299–0.371. The group binary threshold and three-participant eligibility
minimum also fail.

### 1. Participant/session accounting

Confirmed from the fixed cohort and the five session entries in the saved
diagnostics: four people, five sessions, with both sub-015 sessions retained
in the same development cohort. Session-level eligibility is all-or-nothing
across the baseline-versus-stimulus, baseline-category, linear-order, and
order-plus-previous-class checks. Participant eligibility is true if at least
one of that participant's sessions is eligible.

### 2. Event labels, timestamps, and epoch indices

The category is parsed from the BIDS `trial_type` string
(`Perception_image_<category>_<complexity>`), not from the numeric `value`
alone. In the five development event tables, every selected pictorial
perception row's BIDS `sample` exactly equals rounded `onset * 1024 Hz`.
Every selected event also has a matching preprocessed-FIF annotation label;
the largest onset difference after MNE's annotation time conversion was
approximately 0.5 microseconds.

The numeric event values are session-dependent. Their category/complexity
mapping was consistent within each session, but the ranges differed:

| Session(s) | flower c/m/s | guitar c/m/s | penguin c/m/s |
|---|---|---|---|
| sub-03/ses-03, sub-010/ses-01, sub-015/ses-02 | 101/102/103 | 104/105/106 | 107/108/109 |
| sub-015/ses-01 | 98/99/100 | 101/102/103 | 104/105/106 |
| sub-018/ses-01 | 89/90/91 | 92/93/94 | 95/96/97 |

The code rounds BIDS onset to the nearest sample after resampling the
continuous raw recording to 64 Hz, then extracts perception epochs from
`-0.5` through `+3.0` seconds inclusive. This is 225 samples per epoch:
relative sample indices `-32` through `+192`. The v2 baseline `[-0.5, 0)`
uses indices `-32` through `-1` (32 samples); the binary control's first
stimulus half-second `[0, 0.5)` uses indices `0` through `31`.

These indices establish that the baseline precedes the **BIDS event marker**.
They do not prove it precedes the actual visual display onset. The event
sidecar has no trigger channel (`TriggerChannelCount: 0`) and reports
`SoftwareFilters: n/a`; no photodiode or measured display-latency field was
found in the inspected local metadata. Exact photon-onset timing is
therefore unverified.

### 3. Filtering and resampling provenance

The preprocessed FIF headers inspected for all five development sessions
report 1024 Hz, 124 EEG channels, `highpass=1 Hz`, and `lowpass=512 Hz`.
The BIDS EEG JSON reports `SoftwareFilters: n/a`; the channel metadata report
cutoffs of 0 and 512 Hz. These records do not explain the historical
preprocessing represented by the FIF derivative.

The current cache-building code applies a 30 Hz low-pass to the **continuous
recording before epoch extraction** when the FIF header's low-pass exceeds
30 Hz, then resamples the continuous raw to 64 Hz, and only afterward creates
epochs. In the inspected MNE 1.13.2 environment, `Raw.filter` defaults to
`phase="zero"` and `Raw.resample` defaults to FFT resampling. The repository
call does not override those defaults. Zero-phase filtering is acausal and
can spread signal across the event boundary; the existing preprocessed
derivative's earlier filter history is not established by the inspected
metadata.

This is a **plausible contamination path**, not a demonstrated explanation
for the elevated baseline-category score. The v2 result remains valid as a
gate failure under its implemented preprocessing, but its baseline samples
cannot be assumed to be free of backward filter smearing. No alternative
filter, epoch, or pipeline was run to select a passing result.

### 4. Trial structure, balance, and predictability

Class counts are balanced at 50/50/50 in sub-03, sub-010, and sub-015 ses-02.
Sub-015 ses-01 has 35/39/35 (flower/guitar/penguin); sub-018 has 34/29/27.
The splitter partitions chronological trials into contiguous blocks, samples
equal class counts for each test block, and excludes each held block and its
five-trial neighborhood from training. The saved score files record the
exact block bounds and per-class counts. Five folds were possible for the
three 150-trial sessions; the two lower-count sessions used three folds.

The existing adjacent-category transition checks were not significant in
any development session (unadjusted chi-square p-values: .479, .376, .596,
.517, .084). The fixed sequence-only classifier did flag linear trial order
in sub-010/ses-01 (BA .378; its null 5th–95th interval was .300–.367).
At the group level, linear order BA was .337 within its null interval
.314–.353; prior pictorial class and order-plus-previous-class group
controls were also within their intervals. Thus the existing checks do not
show a general group-level sequence explanation, but trial order is a
session-specific warning and does not rule out other design/timing effects.

The raw chronological block class counts (flower/guitar/penguin), followed
by the number retained **per class** in the balanced test fold, were:

| Session | Raw class counts per contiguous block | Balanced test trials per class |
|---|---|---|
| sub-03/ses-03 | 13/9/8; 9/9/12; 8/13/9; 9/13/8; 11/6/13 | 8; 9; 8; 8; 6 |
| sub-010/ses-01 | 15/9/6; 7/12/11; 14/6/10; 7/12/11; 7/11/12 | 6; 7; 6; 7; 7 |
| sub-015/ses-01 | 8/15/14; 8/14/14; 19/10/7 | 8; 8; 7 |
| sub-015/ses-02 | 9/7/14; 12/9/9; 9/9/12; 5/17/8; 15/8/7 | 7; 9; 9; 5; 7 |
| sub-018/ses-01 | 13/7/10; 11/12/7; 10/10/10 | 7; 7; 10 |

The raw block counts vary, particularly in sub-010 and sub-015/ses-02.
Balancing applies to the sampled test labels and does not make the underlying
task sequence balanced. The fixed linear-order diagnostic tests only a
normalized linear trial-position feature, not every possible nonlinear
block-specific schedule.

The timeline audit found no inferred prior-task overlap with the `[-0.5, 0)`
baseline. The shortest interval from inferred prior-task end to the
perception marker was about 0.73 seconds, leaving about 0.23 seconds between
that end and baseline start. Task durations are inferred because BIDS event
durations are zero. No task-sequence result establishes the cause of the
baseline-category signal.

### 5. Split and permutation definitions

For three-class controls, the test unit is a trial selected from a
chronologically contiguous block; each test fold is class-balanced by
subsampling to the smallest class count in that block. Training excludes
the whole held block plus five trials on each side, then balances training
classes. The observed out-of-fold predictions are fixed for the
permutation calculation.

Each of 199 session-null replicates independently shuffles the held-out
labels **within each fixed test fold**, preserving that fold's label counts,
and scores the shuffled labels against the already-computed predictions.
The classifier is not refit for each permutation. For the group null, each
replicate independently draws one session-null score per session, averages
sessions within each participant, then averages the four participants.
`0.299–0.371` is the 5th and 95th percentile of these 199 group-null means
(using the implementation's `numpy.percentile` calculation). It is not a
confidence interval for the observed group score and is not itself a
p-value.

The saved report separately gives an upper-tail group permutation p-value
of 0.015 using a plus-one exceedance calculation. That p-value is a distinct
reported statistic; it is not inferred from the interval alone. These
permutations are conditional on the fixed folds, test labels' within-fold
counts, and fitted predictions; they do not repeat model fitting or the
selection/tuning procedure.

The binary baseline-versus-stimulus control uses a separate split whose
unit is an adjacent baseline/stimulus pair. Both pair members remain in the
same fold; five neighboring pairs are excluded from training. This is
temporal task discrimination, not category decoding.

### 6. Display/event timing

The BIDS event time and corresponding FIF annotation agree to within the
conversion precision described above. This verifies event-file alignment,
not visual presentation time. The inspected EEG JSON lacks a trigger
channel and photodiode measurement; no screen latency or fixed
trigger-to-display delay is documented in the local files. Do not apply a
guessed time correction.

### Current disposition

The cause of the baseline-category anomaly remains unresolved. Keep
confirmatory ds004306 perception, imagery, and transfer analyses paused.
Documentation, software tests, general pipeline engineering, and separately
labeled THINGS-EEG2 development may proceed under the advisor decision in
[`decisions.md`](./decisions.md). Any revised ds004306 procedure requires a
new versioned, predeclared, advisor-approved protocol and explicit data
authorization; preserve the v2 output as the original failed result.

## 2026-12-31 — Requirements and inventory documentation update

Updated the software/research-pipeline requirements, added the maintained
dataset inventory, redirected the legacy inventory filename, and corrected
README status text to reflect the advisor-approved pause. Recorded the
exploratory-only status of any ds004306 timing/filter sensitivity check.
These changes were documentation-only. **Tests were not rerun for this
documentation update.**
