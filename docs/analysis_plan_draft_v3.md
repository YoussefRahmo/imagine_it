# Draft Analysis Plan v3: Time-Resolved Perception Response and Category Test

**Status:** DRAFT for advisor review; not a lock or preregistration.
**No v3 tag has been created.**
**Current confirmatory access guard:** `analysis-plan-v2`.
**Dataset:** OpenNeuro ds004306 v1.0.1.
**Population:** Fixed development/confirmatory participant split in
`configs/participant_split.json`.

This draft does not authorize opening confirmatory EEG. The existing
`analysis-plan-v2` access guard remains in force until the advisor approves
the proposed changes and a separately committed plan is tagged.
`analysis_plan_locked.md` and `analysis_plan_locked_v2.md` remain untouched.

## 1. Why propose v3?

The v2 pre-category gate failed. Its long-window, high-dimensional
baseline-versus-stimulus classifier averaged 0.753 against a required 0.85;
only sub-015/ses-01 exceeded 0.85. The 0.85 cutoff was an operational
default, not a physiology-based threshold. Two sessions scored 0.803 and
0.847, and sub-018 scored 0.550. Separately, baseline-category balanced
accuracy was 0.384, above its group null interval of 0.299-0.371.

The v6 development-only time-resolved follow-up found:

- The posterior ERP group peak was 328 ms; the broad group half-peak range
  was 281-406 ms. The participant-bootstrap 95% interval for peak latency
  was 109-563 ms.
- Four of five sessions had a significant label-free posterior response
  cluster; sub-018 did not. The 78 ms low-dimensional paired control had a
  best score of 0.594 in sub-018, only 0.094 above binary chance and selected
  across multiple windows.
- No participant-level category cluster was significant for posterior or
  all channels, for either shrinkage LDA or logistic regression.
- Category LOPO analysis selected no window because none of the other-three-
  participant training sets had a significant category cluster.
- A response-defined posterior LOPO window gave a mean shrinkage-LDA
  post-minus-pre difference of 0.025, with bootstrap 95% CI
  [-0.028, 0.085]. This interval includes zero.

These are development data and are not an unbiased performance estimate.
The numerical cutoffs and candidate response interval below were chosen
after examining these results; this selection is explicitly post hoc and
requires advisor approval.

## 2. Research questions

- **W1, label-free timing:** Is there a reproducible post-picture evoked
  response over the fixed posterior channels, and when does it occur?
- **W2, category information:** Does the fixed response interval carry
  category information beyond a duration-matched pre-stimulus interval?
- **H1:** The participant-equal mean post-minus-pre balanced-accuracy
  difference for perception is greater than zero.
- **H2:** Imagination decoding remains outside this plan and is not run
  unless a later advisor-approved plan authorizes it.

Results remain labelled **perception**, not imagination or image
reconstruction.

## 3. Fixed data boundary and common evaluation

Keep the v2 split and all v2 protections:

- Development participants: `sub-03`, `sub-010`, `sub-015`, and `sub-018`.
- Confirmatory participants: `sub-08`, `sub-011`, `sub-012`, `sub-013`,
  `sub-014`, `sub-016`, `sub-017`, and `sub-019`.
- Do not read, download, cache, plot, or score confirmatory data until the
  advisor approves a final plan, it is committed and tagged, and the guard
  is explicitly updated.
- Use only the existing preprocessed 64 Hz perception epochs, preserve the
  event marker and v2 timing/exclusion rules, and report exact trial/class
  counts, folds, temporal gaps, channel names/counts, and exclusions.
- Use up to five contiguous class-balanced trial folds, five-trial gap,
  deterministic class-balanced training, and fold-local scaling.
- Primary channel set: the fixed posterior montage. All 124 EEG channels
  are secondary.
- Fixed models: shrinkage LDA (primary) and logistic regression (secondary).
  Do not add, replace, or tune models in response to accuracy.
- Keep the v2 sequence-only controls as reported diagnostics. If a
  sequence-only signal is outside its prespecified null interval, report
  it; do not tune a category model to compensate.
- Use participant-equal group summaries and participant bootstrap intervals.
  Sessions from a participant are averaged equally before the group
  calculation.

## 4. Check 1 replacement: label-free evoked response

Replace the v2 long-window/high-dimensional binary classifier gate with a
label-free response test. Do not retain 0.85 as the response threshold.

1. Pool all perception trials without using category labels. Baseline-correct
   each trial/channel using only `[-0.2, 0)`.
2. Compute the signed average ERP over the fixed posterior channels and GFP.
   Report the per-timepoint two-sided t-test against zero and show its
   uncorrected p-values as descriptive only.
3. Use a two-sided trial-wise sign-flip cluster-permutation test (199
   permutations, cluster-forming alpha .05) to control the response test's
   family-wise time comparison.
4. **Proposed session pass rule:** require at least one significant posterior
   response cluster (`p < .05`) with a cluster start at or after 50 ms and
   a cluster end no later than 800 ms. The 50-800 ms interval is a broad
   early visual-response range selected from visual-response physiology and
   the development ERP timing. This replaces v2's arbitrary 0.85 classifier
   cutoff with an explicit signal-response criterion.
5. Report onset, peak, main half-peak interval, GFP, cluster range/p-value,
   and participant-bootstrap group uncertainty. Apply this same rule,
   baseline, channels, epoching, and cluster test to confirmatory sessions.
6. This rule was set after development inspection. It is not a universal
   physiological boundary and must be approved before confirmatory access.
   Under the current development diagnostics it would pass sub-03/ses-03,
   sub-010/ses-01, and both sub-015 sessions; sub-018/ses-01 has no
   significant posterior response cluster.

The 78 ms time-resolved binary classifier remains a descriptive secondary
diagnostic. Do not gate eligibility on its maximum-over-time score; selecting
the best of many windows biases that score upward.

## 5. Time-resolved category control and primary H1 estimand

1. Evaluate five-sample (78 ms) windows, advanced one sample (15.6 ms) at a
   time, from -0.5 to +1.0 seconds. Use identical fixed folds and gaps at
   every time point.
2. Show per-session and participant-level category curves, the chance line
   (1/3), and 199 within-fold shuffled-label bands. The pre-stimulus
   interval is a control and must be reported, not used to select a
   post-onset window.
3. Test participant-level curves with one-sided cluster-based
   sign-flip permutation inference across participants; do not run a separate
   significance test at every time point. Report all clusters, p-values,
   and participant-bootstrap boundary intervals only for clusters that
   pass the prespecified cluster test.
4. **Primary estimand:** for each participant, evaluate the fixed post
   response interval and an equal-duration pre-stimulus window ending at
   zero; subtract the pre balanced accuracy from the post balanced accuracy.
   Average sessions equally within participant. Report the participant-equal
   mean difference, participant bootstrap 95% CI, and one-sided participant
   sign-flip permutation p-value. Report the baseline curve and its
   cluster test as a separate leakage control.
5. Group inference uses the participant as the unit. Do not treat windows,
   trials, or sessions as independent participants. Enumerate all
   participant sign-flip assignments for the group cluster and primary
   estimand tests (there are at most 256 at the proposed confirmatory
   minimum); use a bootstrap over participants for uncertainty.
6. **Proposed confirmatory H1 success rule:** require a positive mean
   post-minus-pre difference, a one-sided exact sign-flip `p < .05`, and a
   participant-bootstrap 95% CI whose lower bound is above zero. The
   minimum of six eligible confirmatory participants allows this exact
   one-sided test to attain `p < .05`. The advisor must approve the rule
   before a v3 lock. No H2 test is included.

The current analysis found no significant category cluster. It therefore
does not identify a category-optimal interval. The fixed candidate below is
the **label-free response interval**, not a claim that category is already
decodable there.

## 6. Window selection and LOPO safeguards

- In development, derive a label-free response window for each held-out
  participant from the other three participants only.
- The posterior LOPO windows overlapped at **281-391 ms**. Propose freezing
  the five-sample, 78 ms interval `[19/64, 24/64)` seconds (approximately
  297-375 ms) as the v3 category candidate. It is centered within the
  intersection of the four posterior LOPO ranges and lies inside the group
  ERP half-peak interval. The matched pre-stimulus interval is
  `[-5/64, 0)` seconds.
- The current data did not produce any category-derived significant
  cluster, so category-cluster LOPO held-out scores are not estimable. Do
  not use the highest single-time score as a fallback selection.
- Apply the frozen response window and equal-duration pre window to each
  held-out participant using blocked folds. Compare those participant-held-
  out estimates with an explicitly labelled all-development-window
  comparator. Report the spread of LOPO start/end estimates and the four-
  participant limitation.
- If an advisor requires a category-cluster-derived window as a prerequisite,
  the present development result means no window is available and the
  analysis stops. Use of the label-free candidate requires explicit
  approval.

## 7. Minimum participants and stopping rules

- Require at least **3 of 4 development participants** to retain one or
  more sessions passing the label-free Check 1 and data/timing validation.
  If fewer remain, stop and report the development study as underpowered.
- Require at least **6 of 8 confirmatory participants** to retain one or
  more sessions passing the same rules. If fewer remain, report confirmatory
  H1 as underpowered and do not test it.
- If the confirmatory participant-level pre-stimulus category curve has a
  significant cluster, stop H1 interpretation pending investigation of
  baseline predictability; do not shift the window or change the model.
- Apply all response, baseline, sequence, channel, timing, fold, and
  participant rules identically to confirmatory participants. Do not
  substitute participants or alter windows after seeing confirmatory data.
- The current label-free response results meet the proposed 3-of-4
  development minimum, but category clusters were absent and the
  post-minus-pre development CI includes zero. This is not positive
  development evidence. The advisor must decide whether a confirmatory test
  of the frozen post-minus-pre estimand is still scientifically justified.
- Until that decision is made, **do not access confirmatory data**.

## 8. Advisor decisions requested

1. Approve replacing the v2 0.85 long-window classifier threshold with the
   posterior label-free cluster criterion, including the 50-800 ms range,
   two-sided test, and 199 sign-flip permutations.
2. Approve the frozen `[19/64, 24/64)` second posterior response candidate
   and its use for the post-minus-pre estimand despite no significant
   category cluster in development.
3. Approve shrinkage LDA as primary, logistic regression as secondary, and
   the all-channel analysis as secondary; do not add models.
4. Approve participant-level cluster inference, the post-minus-pre primary
   estimand, bootstrap intervals, and the confirmatory success rule.
5. Approve the three-development/six-confirmatory participant minima and
   confirm that confirmatory analysis remains stopped if any minimum fails.
6. Decide whether confirmatory analysis is justified when the current
   development category clusters are absent and the post-minus-pre interval
   includes zero.

No v3 plan is locked by this document. The guard remains tied to
`analysis-plan-v2`; no confirmatory data have been accessed.
