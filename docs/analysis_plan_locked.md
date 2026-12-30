# Locked Analysis Plan v1

**Status:** LOCKED for this analysis; advisor approval is pending.
**Lock tag:** `analysis-plan-v1`
**Dataset:** OpenNeuro ds004306, snapshot 1.0.1
**Plan date:** 2026-12-27

This plan is committed and tagged before any confirmatory EEG is opened.
Confirmatory runs must use this exact plan. Changes after the tag are
exploratory and require a new explicitly versioned plan before another
confirmatory run.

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

The fixed seed-42 split is in `configs/participant_split.json`:

- **Development (4 people):** `sub-03`, `sub-010`, `sub-015`, `sub-018`.
- **Confirmatory (8 people):** `sub-08`, `sub-011`, `sub-012`, `sub-013`,
  `sub-014`, `sub-016`, `sub-017`, `sub-019`.

`sub-03` and `sub-015` are reserved for development because their signal
results or event tables were already examined in the prior pilot. Seed 42
selects two additional development IDs from the remaining participants. A
person, not a session, is the split unit; both `sub-015` sessions stay in
development. The confirmatory IDs and their sessions must not be downloaded,
loaded, cached, plotted, summarized, or scored until the locked-plan guard
passes.

Twelve participants are listed in the dataset, so the fewer-than-nine
participant fallback is not triggered. The confirmatory participant count is
eight. If the remote dataset later proves to lack one of these participants'
event data or preprocessed derivatives, record that fact; do not substitute
another participant after seeing results.

## Data checks and preprocessing

For each session, sort pictorial perception events by onset and verify event
sample alignment, epoch shape, class counts, channel names/order, sampling
rate, and derivative filter metadata before classification. The Stage 0
audit found exact `sample = onset * 1024` alignment for all local event rows.
The current sub-03 FIF header reports 1024 Hz, 124 EEG channels, and a 1 Hz
high-pass; the dataset's preprocessed high-pass is inherited, not
reconstructed. Apply a 30 Hz low-pass before downsampling to 64 Hz. Record
the effective passband from every source FIF header; do not claim a 1 Hz
lower edge if a derivative does not preserve it.

Extract perception data with at least 0.5 s of pre-onset padding, filter and
resample to 64 Hz, then retain the pre-stimulus baseline `[-0.5, 0)` and
stimulus interval `[0, 0.8]`. Cache complete pictorial perception epochs
(0-3 s) and imagination epochs (0-4 s) at 64 Hz for provenance and later
planned analyses. Align arrays by channel name, assert unique names, and
fail on incompatible channel sets rather than silently relying on array
position.

The posterior set is defined from the derivative's MNE montage as EEG
channels with head-coordinate `y < -0.02 m` and `z > 0 m`, excluding `M1`
and `M2`; on sub-03 this selects 39 channels. The all-channel set contains
all 124 EEG channels. Report the actual channel names/counts for every
session.

Run two fixed sanity checks before interpreting category decoding:

1. Binary classification of paired pre-stimulus baseline versus post-onset
   perception segments is expected to be near-perfect. Keep both segments
   from a trial in the same fold. This tests event/epoch alignment, not
   category decoding; a shortfall triggers a data/epoch audit, not model
   tuning.
2. Three-class decoding from the pre-stimulus baseline should be near chance.
   Also verify a label-shuffled evaluation returns a permutation null near
   1/3. If a sanity check fails, diagnose alignment, channel order, epoch
   lengths, filtering, or label mapping before evaluating H1; do not change
   the locked model/search space to improve category scores.

## Fixed model and window search

The only model families in this perception round are:

1. `StandardScaler` plus multiclass logistic regression with `C` in
   `{0.01, 0.1, 1.0}`, `class_weight="balanced"`, and a fixed random seed.
2. `StandardScaler` plus shrinkage LDA (`solver="lsqr"`,
   `shrinkage="auto"`).
3. xDAWN covariance estimation (`nfilter=4`, Ledoit-Wolf covariance),
   Riemannian tangent-space mapping, and logistic regression with `C` in
   `{0.01, 0.1, 1.0}`.

Each model is evaluated with both the all-channel and posterior-channel sets.
The fixed candidate windows, in seconds from picture onset, are:

- Sliding 200 ms windows, 100 ms step: `[0.0,0.2]`, `[0.1,0.3]`,
  `[0.2,0.4]`, `[0.3,0.5]`, `[0.4,0.6]`, `[0.5,0.7]`, `[0.6,0.8]`.
- Cumulative windows: `[0.0,0.4]`, `[0.0,0.6]`, `[0.0,0.8]`.

For each outer training fold, choose the candidate with the highest mean
inner-fold balanced accuracy. Resolve exact ties by the lexicographically
sorted candidate ID. All scaling, xDAWN filters, covariance estimates,
tangent-space mappings, and classifier fits are fold-local. No EEGNet,
band-power features, or further models are added in this round.

## Nested evaluation and reporting

Within each participant-session, outer folds use up to five class-balanced
contiguous test blocks in recording order, at least five test trials per
class, and a five-trial training gap on each side. Training trials are
class-balanced with deterministic sampling. Report the realized fold count
and trials/class; if a session cannot meet the fixed minima, report it as
unevaluable under this plan.

Inner folds are formed only from the outer-training trials. They use up to
five class-balanced contiguous validation blocks, at least two validation
trials per class, and the same five-trial gap. Map inner indices back to the
original time order and discard any validation window that is not contiguous
in that order. Require at least two valid inner folds; otherwise report a
nested-selection failure rather than falling back to random CV.

For each participant, aggregate session-level outer-fold balanced accuracy
with an equal-weight mean across that person's sessions. Report accuracy,
balanced accuracy, per-class and per-complexity scores, trial counts,
number of folds, gap, excluded trials, and the permutation-null mean. Also
report leave-one-session-out results for participants with two sessions.
Do not report cross-person generalization as established by a within-person
model.

The time-resolved plot shows outer-fold performance for each fixed sliding
200 ms window. For each plotted window, channel set and model are selected
inside that outer fold's inner CV. Plot participant points and group means;
do not run or interpret separate significance tests at each time point.

For group inference, report the participant mean and a 95% percentile
bootstrap confidence interval (10,000 resamples over participants, fixed
seed 42). Test the participant balanced accuracies against 1/3 with a
one-sided one-sample t-test at alpha 0.05. Report a participant-level
permutation null using the same outer test blocks (199 permutations, labels
shuffled within each test block) and its mean; the null mean should be near
1/3. The permutation result is a diagnostic, while the prespecified
one-sample test is the H1 decision rule.

At 150 trials and 50/class, nominal binomial uncertainty near chance is
about +/-7.5 percentage points per participant; serial dependence can make
it larger. The group interval is therefore primary. The analysis includes
only one participant-level observation per person.

## H1 decision gate and conditional analyses

The development H1 positive control passes only when the development
participant mean is above 1/3 and the one-sided group test has `p < 0.05`.
If it fails after this single fixed method round, stop. Report that
three-class perception decoding was not achieved with this fixed
data/pipeline, list all event, epoch, channel, baseline, and shuffle checks,
and do not tune more models, inspect confirmatory EEG, or evaluate H2 with
the new features. This stop result does not prove that decoding is
impossible with every possible method or dataset.

If and only if H1 passes on development participants, run one confirmatory
analysis on the eight listed confirmatory participants. Test H1 and H2 with
the same locked nested procedure and report both; apply Holm correction to
the two confirmatory group tests at family-wise alpha 0.05. Only after that
run H3 on the existing virtual device profiles (an optimistic channel-subset
upper bound) and H4 using perception-trained models on imagination trials.
For H4 keep matched perception/imagination trial pairs together and state
that the dataset has no unique picture ID; residual perception activity is a
possible confound. H3 and H4 are exploratory.

No confirmatory participant data has been read at the time this plan is
locked. The analysis program must verify that the current plan exactly
matches `analysis-plan-v1` before opening any confirmatory cache or source
file. Anything run after a plan change is exploratory.
