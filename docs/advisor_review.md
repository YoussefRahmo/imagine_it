# Advisor Review: EEG Perception Positive Control

**Status:** Awaiting advisor approval.
**Scope:** Proposal for a no-headset analysis of ds004306.

## Question and hypotheses

Can stimulus-locked EEG distinguish the seen categories penguin, guitar,
and flower, and does a fixed model generalize above the 1/3 chance level?
H1 is above-chance perception decoding across participants. H2 is
above-chance imagination decoding (a null is valid). H3 is reduced accuracy
as channels are removed, with most information in posterior channels. H4 is
perception-to-imagination transfer and is exploratory. Seen-image results
will not be described as imagery evidence.

## Proposed design

The dataset tree has 12 participants and 15 participant-sessions. Four
participants are reserved for development (`sub-03`, `sub-010`, `sub-015`,
`sub-018`); eight are confirmatory. Previously examined `sub-03` and
`sub-015` are development-only; seed 42 selects the other development IDs.
Both sessions of a participant stay in that participant's assigned set.
Confirmatory data remain unopened until the exact plan is committed and
tagged `analysis-plan-v1`.

The perception positive control uses 1-30 Hz data as preserved by the
preprocessed FIF, low-pass 30 Hz, 64 Hz sampling, and stimulus-locked
amplitudes from 0-0.8 s. Candidate windows are fixed 200 ms windows at
100 ms steps plus 0-0.4/0-0.6/0-0.8 s. Candidate channels are all 124 EEG
channels or the fixed 39-channel posterior montage. Models are scaled
logistic regression, shrinkage LDA, and xDAWN covariance + Riemannian
tangent space + logistic regression. Window, channel set, model, and
regularization are selected only by nested blocked CV on development
training folds.

Within each session, evaluation uses up to five class-balanced contiguous
trial blocks, a five-trial train/test gap, fold-local preprocessing, and
deterministic class balancing. The same temporal constraints apply to inner
CV. Results include per-participant metrics, complexity/class breakdowns,
permutation-null means, and a 95% bootstrap interval over participants.

## Success, uncertainty, and risks

The development positive control passes if mean participant balanced
accuracy is above 1/3 and a one-sided one-sample t-test gives `p < 0.05`.
If it fails after this one fixed model round, stop; do not add models, open
confirmatory data, or analyze new-feature imagination results. Confirmatory
H1 and H2 use Holm correction at family-wise alpha 0.05. At 150 trials
(50/class), nominal single-participant uncertainty near chance is about
+/-7.5 percentage points, likely larger with temporal dependence; group
uncertainty over four development/eight confirmatory participants is the
primary evidence.

Risks include the 12-versus-13 participant metadata discrepancy, missing
unique picture IDs, repeated perception/imagination pictures, residual
perception signal, eye/muscle artifacts, variable imagery ability, a
preprocessed full-montage derivative, and optimistic virtual-device
subsets. The observed sub-03 FIF header reports a 1 Hz high-pass; confirm
the effective filter metadata for every session.

## Decisions requested

1. Approve the five-trial gap for both outer and inner folds.
2. Approve reserving previously examined participants for development and
   the fixed seed-42 split.
3. Approve the above-chance-only decision threshold and one-sided group
   test; specify a minimum practically useful effect if one is required.
4. Confirm that the 12-person OpenNeuro tree is the analysis population
   despite the dataset README's 13-person statement.
5. Approve that H3 virtual channel subsets are reported as optimistic
   upper bounds, not real-headset performance.

The detailed, reproducible procedure and confirmatory stop rule are in
`analysis_plan_locked.md`. Advisor approval is pending; the analysis is not
presented as a preregistered or independently approved study.
