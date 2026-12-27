# Locked Analysis Plan v2

**Status:** LOCKED for this analysis; advisor approval is pending.
**Lock tag:** `analysis-plan-v2`
**Dataset:** OpenNeuro ds004306, snapshot 1.0.1
**Plan date:** 2026-12-27
**Supersedes:** v1 only where this version explicitly says so; v1 remains
unchanged at tag `analysis-plan-v1`.

This plan is committed and tagged before any confirmatory EEG is opened.
Confirmatory runs must use this exact file. A later change requires a new
versioned plan and tag before another confirmatory run.

## Version 2 changes and rationale

The five development sessions were used only for event/timing diagnostics,
sanity controls, and the fixed checks described below. No H1/H2 category
search or confirmatory analysis was run.

1. The event timeline uses durations reported by Wilson et al. because every
   BIDS event `duration` is zero. It found no overlap with the existing
   `[-0.5,0)` baseline. Keep the v1 event-marker onset and baseline window;
   no evidence supports a correction or a different baseline.
2. Replace the qualitative v1 sanity language with numeric, per-session and
   group-level pass rules below. These are operational gates, not universal
   physiological constants.
3. Add fixed trial-order-only and order-plus-previous-class controls to
   address the session-specific sequence signal. These controls are
   diagnostics only; they are not candidate H1 models.
4. Exclude sessions that fail any defined sanity gate before computing
   category scores, and define participant minimums and the group stop rule.
5. Correct the v1 uncertainty description: at 50 trials/class and chance
   recall 1/3, the independent-binomial standard error of balanced accuracy
   is about 6.7 percentage points, approximately a 13.1-point 95% margin.
   Temporal dependence can make uncertainty larger.

The numeric thresholds were set after viewing development-only results.
That makes development results and the chosen thresholds biased for
performance claims. The confirmatory participants remain unopened, so the
single confirmatory run remains the unbiased test of the locked procedure.

## Research questions and hypotheses

- **H1:** Seen-picture category is decoded above chance across participants
  from stimulus-locked perception EEG.
- **H2:** Imagined-picture category is decoded above chance across
  participants. A null result is valid.
- **H3:** Perception accuracy falls as channels are removed, and posterior
  channels retain most of the signal.
- **H4:** A perception-trained model transfers to imagination. This is
  exploratory.

Perception is the positive control. H2 is not evaluated with the new
time-domain features unless the development H1 gate passes. Perception
results are never described as imagery results.

## Participants, split, and data boundary

The public file tree contains 12 participant folders and 15 participant
sessions. The local `participants.tsv` has 12 IDs; the dataset README says
13 participants; Wilson et al. report 12 participants and 15 sessions.
`participants.tsv` IDs `sub-10` through `sub-19` correspond to BIDS folders
`sub-010` through `sub-019`.

The fixed seed-42 split in `configs/participant_split.json` is unchanged:

- **Development (4 people):** `sub-03`, `sub-010`, `sub-015`, `sub-018`.
- **Confirmatory (8 people):** `sub-08`, `sub-011`, `sub-012`, `sub-013`,
  `sub-014`, `sub-016`, `sub-017`, `sub-019`.

`sub-03` and `sub-015` remain development-only because their signal results
or event tables were previously examined. Seed 42 selects two additional
development IDs from the remaining participants. A person, not a session,
is the split unit; both `sub-015` sessions stay in development. Confirmatory
IDs and their sessions must not be downloaded, loaded, cached, plotted,
summarized, or scored until the v2 plan guard passes.

Do not replace a participant after seeing results. If the remote dataset
lacks one of the fixed participants' event data or preprocessed derivatives,
record the fact and apply the minimum-participant rule below.

## Data checks, timing, and preprocessing

For each session, sort pictorial perception events by onset and verify event
sample alignment, epoch shape, class counts, channel names/order, sampling
rate, and derivative filter metadata before classification. Use the BIDS
event marker as the analysis onset. The authors' notebooks epoch from
annotation events and crop pictorial perception to three seconds; the paper
and accessible processing code document no photodiode measurement or fixed
screen/trigger latency. The marker is therefore the defensible onset, not a
claim of exact photon onset.

For timeline checks, infer task intervals from the paper: imagination tasks
last 4 seconds, image/text perception 3 seconds, and auditory perception 2
seconds. These intervals are inferred because BIDS `duration` values are
zero. Check all preceding annotated task intervals, including task labels
from every modality and task; an intervening rest marker does not erase a
preceding task interval.

Keep the v1 preprocessing and epochs. Extract perception data with at least
0.5 seconds of pre-onset padding, filter and resample to 64 Hz, retain the
baseline `[-0.5,0)` and stimulus interval `[0,0.8]`, and cache complete
pictorial perception epochs (0-3 seconds) and imagination epochs (0-4
seconds). Apply a 30 Hz low-pass before downsampling. Record the effective
passband from every source FIF header; do not claim a 1 Hz lower edge if a
derivative does not preserve it. Align arrays by unique channel name and
fail on incompatible channel sets.

The posterior set remains the derivative-montage EEG channels with head
coordinate `y < -0.02 m` and `z > 0 m`, excluding `M1` and `M2`; on sub-03
this selects 39 channels. The all-channel set contains all 124 EEG channels.
Report actual channel names/counts for every session.

If a preceding inferred task interval overlaps a perception trial's
`[-0.5,0)` baseline, exclude that trial from all sanity and category
analyses and report it. Do not move or shorten the baseline after seeing
category scores. Apply this trial rule identically in development and
confirmatory sessions. If a session cannot retain the fixed minimum class
counts and construct the required folds after this exclusion, mark the
session unevaluable and exclude it before category scoring. No development
trial overlapped under the corrected timeline.

## Version 2 pre-category sanity gates

All three-class controls use the same fixed session-level folds as the
category analysis: up to five class-balanced contiguous recording-order
test blocks, at least five test trials per class, deterministic
class-balanced training, and a five-trial training gap on both sides of
each held-out block. Use seed 42. Test labels are shuffled independently
within each held-out block for 199 permutations; report the 5th-95th
percentile interval and null mean. Fit scaling and classifiers on training
trials only.

### Session-level checks

Every session must pass all of the following to contribute H1/H2 category
scores:

**(a) Baseline-versus-stimulus positive control.** For each perception trial,
classify its paired `[-0.5,0)` baseline and `[0,0.5)` stimulus segments.
Keep both members of a pair in the same contiguous pair-block fold and use a
five-pair gap. Use five folds where supported, `StandardScaler` plus
balanced logistic regression (`C=0.1`, seed 42), and balanced accuracy
(chance 0.5). The session passes at **balanced accuracy >= 0.85**.

The v1 protocol described this as near-perfect but supplied no numeric
cutoff. The 0.85 minimum is an operational positive-control threshold,
selected before confirmatory data are opened; it is deliberately far above
binary chance and is not a universal physiological boundary. It may exclude
sessions whose positive control is weak.

**(b) Baseline category control.** Classify the three categories using only
the 124-channel `[-0.5,0)` baseline, with `StandardScaler` plus balanced
logistic regression (`C=0.1`, seed 42). Use the same blocked folds and
five-trial gap. The session passes only if observed balanced accuracy is
inside its own **5th-95th percentile** of the 199 fixed-fold
within-test-block label permutations (chance 1/3). Scores above or below
that interval fail.

**(c) Sequence-only controls.** Use no EEG features. Fit the same fixed
balanced logistic diagnostic on (i) normalized perception-trial order alone
and (ii) normalized order plus a one-hot previous annotated task class. The
previous class is the nearest earlier labeled task event across all
modalities; use `UNKNOWN` if none exists. Use the same folds, training
balancing, gap, and 199 test-block permutations as in (b). Both observed
scores must be inside their own **5th-95th percentile** null intervals.
This two-sided rule is intentional: a below-null result also signals that
the session's sequence is not behaving like the null and must be reported.

Previous pictorial class, previous complexity, and detrended baseline
channel means remain required descriptive controls. They do not replace
(c), and they are not additional H1 candidate models.

### Exclusion and participant eligibility

Exclude a session from **both H1 and H2** before computing any category score
if it fails (a), (b), or either component of (c), has a timing/channel/data
validation failure, or cannot form the fixed folds. Record every exclusion
and its exact reason. Do not compute a category score for a failed session.
For a participant with multiple sessions, retain that participant if at
least one session passes; average eligible session scores equally, as in v1.
Do not substitute participants or sessions after looking at category
results.

At least **3 of the 4 development participants** must retain at least one
eligible session before the development H1 gate can be considered. If fewer
remain, stop and report the H1 development gate as underpowered.

At least **6 confirmatory participants** must retain at least one eligible
session. If fewer than six remain, report confirmatory H1/H2 as underpowered
and do not test either hypothesis.

### Group-level sanity rule

Compute group sanity checks at the participant unit, averaging sessions
equally within each participant and then participants equally. Compute
group-level checks from all sessions with valid sanity data, before session
exclusions, so excluding a failed session cannot hide group-level leakage.
For each three-class control, form 199 group-null replicates by independently
drawing a session null score from each session's 199 permutations, averaging
sessions within participant and then participants. Report the group mean,
95% percentile bootstrap interval (10,000 participant resamples, seed 42),
group-null mean and 5th-95th percentile interval.

The development sanity gate passes only if **all** of the following hold:

1. The participant-equal group mean of baseline-versus-stimulus balanced
   accuracy is **>= 0.85**.
2. The participant-equal group baseline-category score is inside its
   group-permutation **5th-95th percentile** interval.
3. Both the group linear-order-only and group order-plus-previous-class
   scores are inside their respective **5th-95th percentile** intervals.
4. At least three development participants retain an eligible session.

Apply the same group-level sanity rule to the confirmatory participants
before computing confirmatory H1/H2 category scores. If any group check
fails, stop the corresponding category analysis and report the failure.
Passing the sanity gate does not itself establish category decoding.

## Fixed model and window search (unchanged from v1)

The only models in the H1 perception round remain:

1. `StandardScaler` plus multiclass logistic regression with `C` in
   `{0.01, 0.1, 1.0}`, `class_weight="balanced"`, and a fixed random seed.
2. `StandardScaler` plus shrinkage LDA (`solver="lsqr"`,
   `shrinkage="auto"`).
3. xDAWN covariance estimation (`nfilter=4`, Ledoit-Wolf covariance),
   Riemannian tangent-space mapping, and logistic regression with `C` in
   `{0.01, 0.1, 1.0}`.

Each model is evaluated with both the all-channel and posterior-channel sets.
The candidate windows, in seconds from the BIDS picture event, remain:

- Sliding 200 ms windows, 100 ms step: `[0.0,0.2]`, `[0.1,0.3]`,
  `[0.2,0.4]`, `[0.3,0.5]`, `[0.4,0.6]`, `[0.5,0.7]`, `[0.6,0.8]`.
- Cumulative windows: `[0.0,0.4]`, `[0.0,0.6]`, `[0.0,0.8]`.

For each outer training fold, choose the candidate with the highest mean
inner-fold balanced accuracy; resolve ties by lexicographically sorted
candidate ID. Scaling, xDAWN filters, covariance estimates, tangent-space
mapping, and classifier fits remain fold-local. No EEGNet, band-power
features, or other H1 candidates are added. The sequence-only controls are
reported beside category scores and are not used to tune candidate accuracy.

## Nested evaluation and reporting (unchanged from v1)

Within each participant-session, outer folds use up to five class-balanced
contiguous test blocks in recording order, at least five test trials per
class, and a five-trial training gap on each side. Training trials are
class-balanced with deterministic sampling. Report realized fold count and
trials/class; a session that cannot meet the fixed minima is unevaluable.

Inner folds are formed only from outer-training trials. They use up to five
class-balanced contiguous validation blocks, at least two validation trials
per class, and the same five-trial gap. Map inner indices to original time
order and discard validation windows that are not contiguous. Require at
least two valid inner folds; otherwise report nested-selection failure
rather than using random CV.

For each participant, aggregate eligible session-level outer-fold balanced
accuracy with an equal-weight mean across that person's sessions. Report
accuracy, balanced accuracy, per-class and per-complexity scores, trial
counts, folds, gap, excluded trials, sequence-only controls, and
permutation-null mean. Also report leave-one-session-out results for
participants with two eligible sessions. Do not report cross-person
generalization as established by a within-person model.

The time-resolved plot shows outer-fold performance for each fixed sliding
200 ms window. For each plotted window, channel set and model are selected
inside that outer fold's inner CV. Plot participant points and group means;
do not run or interpret separate significance tests at each time point.

For H1 group inference, report the participant mean and a 95% percentile
bootstrap interval (10,000 resamples over participants, fixed seed 42). Test
participant balanced accuracies against 1/3 with a one-sided one-sample
t-test at alpha 0.05. Report a participant-level permutation null using the
same outer test blocks (199 permutations, labels shuffled within each test
block) and its mean. The permutation result is a diagnostic; the
prespecified one-sample test is the H1 decision rule.

At 50 trials per class, nominal chance-level balanced-accuracy standard
error is about 6.7 percentage points and the approximate 95% margin is 13.1
points under an independent-binomial model. Serial dependence can make it
larger. The group interval is primary. Use one participant-level observation
per person.

## H1 decision gate and conditional analyses (unchanged from v1)

Only after the v2 session and group sanity gates pass may the single
development H1 search run. The development H1 positive control passes only
when its participant mean is above 1/3 and the one-sided group test has
`p < 0.05`. If it fails after this one fixed method round, stop. Report that
three-class perception decoding was not achieved with this fixed
data/pipeline, list event, epoch, channel, baseline, sequence, and shuffle
checks, and do not tune more models, inspect confirmatory EEG, or evaluate
H2 with the new features. A stop does not prove decoding impossible with
every method or dataset.

If and only if H1 passes on development participants, run one confirmatory
analysis on eligible sessions of the fixed confirmatory participants. Test
H1 and H2 with the same locked nested procedure and apply Holm correction
to the two confirmatory group tests at family-wise alpha 0.05. Only after
that run H3 on existing virtual device profiles (an optimistic channel
subset upper bound) and H4 using perception-trained models on imagination
trials. For H4 keep matched perception/imagination trial pairs together and
state that the dataset has no unique picture ID; residual perception
activity is a possible confound. H3 and H4 are exploratory.

No confirmatory participant data has been read at the time this plan is
locked. Before opening any confirmatory cache or source file, the analysis
program must verify that the current v2 plan exactly matches the content at
Git tag `analysis-plan-v2`. Any analysis run after a plan change is
exploratory and requires a new locked plan before confirmatory access.
