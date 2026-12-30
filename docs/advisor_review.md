# Advisor Review: EEG Perception Positive Control

**Status:** Awaiting advisor review of the v2 gate failure and draft v3;
v1 remains preserved at its original tag.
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
Both sessions of a participant stay in that participant's assigned set. The
v1 protocol was committed and tagged before confirmatory data access; v2 now
locks the additional sanity and exclusion rules. Confirmatory data remain
unopened until the exact v2 plan is committed and tagged
`analysis-plan-v2`.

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

After the v2 sanity gate passes, the development H1 positive control passes
if mean participant balanced accuracy is above 1/3 and a one-sided
one-sample t-test gives `p < 0.05`. If it fails after this one fixed model
round, stop; do not add models, open confirmatory data, or analyze
new-feature imagination results. Confirmatory H1 and H2 use Holm correction
at family-wise alpha 0.05. At 50 trials/class, nominal chance-level
balanced-accuracy standard error is about 6.7 percentage points, or about
13.1 points for an approximate 95% margin under an independent-binomial
model; temporal dependence can make uncertainty larger.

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

The detailed v1 procedure is in `analysis_plan_locked.md`; the current v2
procedure is in `analysis_plan_locked_v2.md`. Advisor approval is pending;
the analysis is not presented as a preregistered or independently approved
study.

## Development-only diagnostics and locked v2 changes

The corrected all-modality event timeline inferred task durations from the
paper because BIDS durations are zero. It found no overlap with `[-0.5,0)`;
the closest prior task ends about 0.726 seconds before the perception
marker, leaving about 0.226 seconds before baseline starts. Pooled posterior
ERP peaks fall at 109-234 ms in all five sessions. The authors' code uses
event annotations as epoch starts, but neither the paper nor accessible
code reports a photodiode or measured display latency, so the BIDS event
marker remains the onset without a numeric correction.

The baseline-category participant mean is 0.384 (chance 0.333; participant
bootstrap 95% CI 0.355-0.407), above the group block-permutation interval
0.299-0.371 (null mean 0.334, p=0.015). Sub-03/ses-03 is above its own
session null. Baseline-versus-stimulus scores range from 0.550 to 0.940;
only sub-015/ses-01 is at least 0.85. Trial order alone is above its session
null in sub-010/ses-01 (0.378 vs 0.367 at the 95th percentile), while
participant-level sequence controls are within their group nulls. Previous
class controls do not consistently explain the baseline result.

For sub-018, baseline and early-stimulus RMS are 7.37 and 8.59 µV; no
channel crossed the relative flat/noisy screen, the BIDS channel table marks
128 rows good, and the derivative has no marked bad channels or BAD/EDGE
annotations. Interpolation provenance is unavailable. Its pooled ERP
contains a PO3 -2.37 µV deflection at 109 ms, so the 0.550 binary control is
not explained by an identified gross onset or channel-quality defect.

Plan v2 retains the v1 onset, `[-0.5,0)` baseline, H1 models, candidate
windows, nested folds, and confirmatory Holm procedure. It adds:

- Per-session baseline-versus-stimulus balanced accuracy **>= 0.85**.
- Per-session baseline-category score inside its own **5th-95th percentile**
  of 199 fixed-fold label permutations.
- Two sequence-only controls—linear trial order and order plus the previous
  annotated task class—each inside its own **5th-95th percentile** null.
- Exclusion from H1/H2 before category scoring when a session fails any of
  these checks; participant means remain equal-weighted across eligible
  sessions.
- A group sanity gate: binary-control participant mean >=0.85, baseline and
  sequence group controls inside their group null intervals, and at least
  three of four development participants with an eligible session.
  Confirmatory analysis is underpowered and not tested if fewer than six
  participants remain.

The thresholds were selected after seeing development-only results.
Development scores are therefore biased; confirmatory participants remain
unopened and provide the unbiased test. The post-tag v2 sanity rerun has
confirmed that only sub-015/ses-01 meets every session threshold, the
baseline group check fails, and the binary group mean is 0.753. At the time
of this v2 gate report, no locked H1/H2 search had been run.

### New decisions requested from the advisor

1. Approve the 0.85 per-session and group binary positive-control threshold.
2. Approve the 5th-95th permutation-interval rule for baseline and both
   sequence controls, including treating a below-null sequence score as a
   failed control.
3. Approve excluding a session from both H1 and H2 when any session gate
   fails, and the group limits of at least three development and six
   confirmatory participants.
4. Approve the group-level baseline/sequence null procedure and the
   participant-equal group binary rule.
5. Approve retaining the BIDS event marker and `[-0.5,0)` baseline without
   an onset correction or window tuning.

The required post-tag v2 sanity rerun has completed on the five fixed
development sessions. Only sub-015/ses-01 passed every session rule; the
group binary-control mean was 0.753, the baseline-category mean was 0.384
outside its 0.299-0.371 group null interval, and only one of four development
participants retained an eligible session. The group sequence controls were
inside their intervals. The overall v2 gate failed, so its locked H1/H2 searches and confirmatory EEG
remain stopped. A separate exploratory time-resolved development analysis
was later run under the v2 guard; it does not override the failed gate. A failed gate is a valid
finding, not a reason to tune a classifier or open confirmatory data.

## v6 development results and draft v3 decisions

The v6 follow-up used only the five fixed development sessions, while the
confirmatory-data guard remained on `analysis-plan-v2`. The complete report,
tables, figures, caveats, and slide summary are in
[`response_window_report.md`](response_window_report.md). A proposed
replacement protocol is in [`analysis_plan_draft_v3.md`](analysis_plan_draft_v3.md);
it is not locked and does not authorize confirmatory access.

Key results:

- The participant-equal posterior ERP peaked at 328 ms; its broad half-peak
  interval was 281-406 ms, with a wide participant-bootstrap peak-latency
  interval of 109-563 ms.
- Four of five sessions had a significant label-free posterior response
  cluster; sub-018/ses-01 did not.
- None of the four participant-level category tests had a significant
  cluster. Category LOPO selected no window.
- The label-free posterior response windows overlapped at 281-391 ms. This
  is a response interval, not a category optimum.
- Posterior shrinkage-LDA LOPO post-minus-pre was 0.025, with bootstrap
  95% CI [-0.028, 0.085]. It includes zero.

The draft proposes replacing the arbitrary v2 0.85 long-window binary gate
with a label-free posterior cluster criterion, and freezing a five-sample
candidate category interval centered within the 281-391 ms LOPO response
intersection. It also proposes an exact participant-level post-minus-pre
test and minimums of three of four development and six of eight
confirmatory participants. All numerical rules were chosen after inspecting
development results; these are proposals for advisor review, not
preregistered conclusions.

### New decisions requested

1. Is a confirmatory test of the fixed post-minus-pre estimand justified
   despite no significant development category cluster and a development
   confidence interval that includes zero?
2. Approve or revise the proposed label-free response pass rule, including
   the posterior channel set, 50-800 ms response range, two-sided cluster
   test, and 199 trial sign flips.
3. Approve or revise the five-sample `[19/64, 24/64)` second candidate
   window and its matched `[-5/64, 0)` baseline window. If a
   category-cluster-derived window is required, confirm that no
   confirmatory category test should proceed because development selected
   none.
4. Approve shrinkage LDA as primary, logistic regression as secondary, and
   all 124 channels as a secondary comparison only.
5. Approve the participant-equal difference estimand, exact participant
   sign-flip inference, bootstrap interval, and proposed confirmatory success
   rule.
6. Approve the three-development/six-confirmatory participant minima and
   the rule that confirmatory analysis stops if either the participant
   minimum or pre-stimulus control fails.

Until these decisions are resolved, the guard remains on v2, confirmatory
participants remain unopened, and no v3 tag should be created.
