# Changelog

## 2026-12-28 - Report time-resolved development results and draft v3

- Completed the warning-strict v2-guarded analysis using only the five
  fixed development sessions; strict result checks confirm that no
  confirmatory data were accessed and no locked H1/H2 search was run.
- Found a 328 ms group posterior ERP peak and significant label-free
  response clusters in four of five sessions. No participant-level category
  cluster was significant, and category LOPO selected no window.
- Reported the label-free LOPO response-window intersection (281-391 ms)
  separately from category-window selection. Posterior shrinkage-LDA
  post-minus-pre was 0.025 (bootstrap 95% CI [-0.028, 0.085]).
- Added the detailed report and figures, updated README and advisor review,
  and drafted (but did not lock or tag) analysis plan v3. Confirmatory
  participants remain unopened and the v2 access guard remains active.
- Validation: 27 warning-strict tests passed; the development analysis
  completed with warnings treated as errors; strict JSON safeguard checks
  passed.

## 2026-12-28 - Add development-only time-resolved analysis

- Added a v2-guarded analysis module for label-free ERP/GFP response timing,
  low-dimensional paired baseline-versus-stimulus time courses, and
  time-resolved perception-category decoding with fixed blocked folds.
- Added posterior-primary and all-channel-secondary evaluation using only
  shrinkage LDA and logistic regression, with fold-local scaling, a
  five-trial gap, conditional 199-permutation label bands, group bootstrap
  intervals, and participant-level cluster permutation tests.
- Added leave-one-participant-out window derivation and synthetic-array tests.
  Final results are summarized in the later 2026-12-28 entry above. No
  confirmatory data were opened.

## 2026-12-27 - Enforce and rerun v2 sanity gates

- Updated the confirmatory-data guard to require the committed
  `analysis-plan-v2` tag and `docs/analysis_plan_locked_v2.md`; v1 remains
  unchanged.
- Added explicit per-session and participant-equal group gate reporting to
  the default development runner. A failed v2 group gate blocks H1/H2 even
  when the optional review acknowledgment is supplied; the runner reports
  the failure with a nonzero exit status.
- Reran all five fixed development sessions after tagging v2. Only
  sub-015/ses-01 passed every session rule; the group binary mean was 0.753,
  the baseline-category mean was 0.384 outside its 0.299-0.371 null interval,
  and only one of four participants remained eligible. Both group
  sequence-only controls were inside their null intervals.
- The v2 gate failed as specified. No H1/H2 category search or confirmatory
  EEG was run. Updated the README and diagnostics report with the rerun.
- Warning-strict pipeline tests: 24 passed; `git diff --check` passed.

## 2026-12-27 - Lock v2 sanity and exclusion gates

- Added `docs/analysis_plan_locked_v2.md` without changing the v1 plan or tag.
  Committed and tagged v2 before any further H1 work or confirmatory access.
- Replaced qualitative preflight expectations with explicit per-session
  thresholds: baseline-versus-stimulus balanced accuracy >=0.85; baseline
  category within its 5th-95th 199-permutation interval; and both
  trial-order-only and combined order/previous-class controls within their
  own null intervals.
- Defined session exclusions before category scoring, participant-equal
  group sanity checks, a three-of-four development-participant minimum, and
  a six-confirmatory-participant minimum. A failed group gate stops category
  analysis.
- Kept the v1 event marker, `[-0.5,0)` baseline, model families, windows,
  nested folds, H1 decision rule, and Holm-corrected confirmatory procedure.
  Advisor approval remains pending.
- The numeric thresholds were selected using development-only diagnostics;
  development estimates are consequently biased, while confirmatory
  participants remain unopened. The v2 sanity rerun is still required;
  H1/H2 and confirmatory analyses remain stopped.

## 2026-12-27 - Development-only leakage and timing diagnostics

- Parsed every preceding event modality (pictorial, orthographic, auditory)
  using paper-reported task durations; the BIDS `duration` values are all
  zero. No inferred previous-task interval overlaps the `[-0.5, 0)` baseline,
  although the shortest inferred quiet gap before baseline is about 0.23 s.
- Added a reproducible development-only diagnostics runner, full
  perception-trial timeline CSV (including six seconds of prior markers and
  task intervals across intervening rest markers), five pooled posterior ERP
  plots, sequence/carry-over controls, fixed-fold permutation intervals,
  group participant-bootstrap summaries, and a sub-018 channel-quality audit.
- Found baseline-category balanced accuracy above the group permutation
  interval (mean 0.384; group null 0.334, 5th-95th 0.299-0.371; p=0.015).
  Trial order alone exceeds its session null in sub-010/ses-01. Baseline-
  versus-stimulus control passes 0.85 in only sub-015/ses-01. These failures
  keep H1/H2 stopped; no category search or confirmatory analysis was run.
- ERP peaks in the 80-250 ms interval and the sub-018 metadata review found
  no evidence for a gross event shift, flat/noisy channels, or recorded bad
  channels. The derivative does not preserve interpolation provenance, and
  no screen-latency calibration was found in the authors' paper/code.
- Kept the v1 baseline window, event-marker onset, models, and nested-fold
  design unchanged because the timeline showed no overlap and no evidence
  supported an onset correction. The next locked plan will add explicit
  numeric baseline/sequence gates and mandatory sequence-only controls.
- Updated the README and added `docs/development_diagnostics.md` with plain-
  language interpretation, exact per-session results, figures, and slide
  summary. No confirmatory EEG or synthetic analysis data were accessed.

## 2026-12-27 - Development preflight and H1 safety gate

- Cached complete real-data perception and imagination epochs for the five
  fixed development sessions; verified matching BIDS/FIF pictorial events,
  finite epochs, consistent 124-channel order, and 39 posterior channels.
- Ran the two locked perception sanity checks. Baseline-category scores were
  generally near chance, with shuffled-label null means of 0.330-0.337.
  Baseline-versus-stimulus scores ranged from 0.550 to 0.940 and did not meet
  the plan's qualitative near-perfect expectation consistently.
- Audited event sample/onset alignment, FIF annotations, channel order,
  epoch lengths, and source filter metadata. No timing, annotation, or
  channel-order mismatch explained the weak binary control.
- Changed the time-domain runner to save a sanity preflight and stop by
  default. The fixed H1 search requires an explicit manual acknowledgment
  after review; no H1, imagination, or confirmatory analysis was run.
- Updated the README with the exact development checks, interpretation,
  missing results, and safe command sequence. The tagged analysis plan was
  not changed.
- Warning-strict test suite: 22 passed; `git diff --check` passed.

## 2026-12-27 - Participant split and locked perception-control protocol

- Reconciled `participants.tsv` (12 IDs), the local README claim (13),
  OpenNeuro v1.0.1 (12 participant folders, 15 event sessions and matching
  preprocessed sessions), and Wilson et al. (12 participants, 15 sessions).
  IDs `sub-10`-`sub-19` in `participants.tsv` map to `sub-010`-`sub-019` in
  the BIDS file tree.
- Reserved `sub-03` and `sub-015` for development because their results or
  event tables were already inspected. With seed 42, added `sub-010` and
  `sub-018` to development; the other eight participants are confirmatory.
  Both sessions of `sub-015` remain in development.
- Checked 144 GB free disk space. The complete remote raw-plus-preprocessed
  snapshot is about 33.8 GB; development participant downloads will be done
  one at a time. No confirmatory EEG has been downloaded or opened.
- Locked one development-only perception method round: 1-30 Hz input as
  available in the preprocessed derivative, 64 Hz samples, 0-0.8 s
  stimulus-locked amplitudes, fixed sliding/cumulative windows, all versus
  coordinate-defined posterior channels, logistic/shrinkage-LDA and
  xDAWN/Riemannian classifiers, selected only by nested blocked CV.
- The pass/fail gate is a one-sided development-participant test against
  1/3 chance at alpha 0.05. If it fails, stop; do not add models or analyze
  new-feature imagination results.
- Added a tag/content guard and tests so confirmatory data access fails until
  `analysis-plan-v1` contains the unchanged locked plan.
- Committed the plan as `79fa3da` and created the `analysis-plan-v1` tag before
  any confirmatory EEG access; advisor approval is still pending.
- Updated `docs/requirements.md` model choices and listed those revisions
  under its `Needs advisor review` section; the previous pilot's evaluation
  rules remain unchanged.
- Added a remote participant/event/FIF inventory and nested-fold construction
  tests, including validation of the checked-in split manifest.

### Needs advisor review

- Approve the five-trial gap, participant reservation/split, one-sided group
  test, and the minimum useful effect threshold (not yet specified).

## 2026-12-27 - Evaluation audit and pilot protocol

- Added a reproducible Stage 0 JSON diagnostic for the legacy split, event
  timing/sample alignment, local session inventory, missing raw `.fdt` files,
  and the unresolved participant-count discrepancy.
- Reproduced the legacy sub-03/ses-03 imagination score (22.7%). Across 199
  shuffled-label permutations using the same folds, null mean accuracy was
  32.9% (SD 4.8%; 5th-95th percentiles 25.3%-41.3%), near 33.3% chance. This
  does not support the hypothesized depressed null, but each old test fold
  contained only one class and therefore violated class-balanced evaluation.
- Replaced the primary evaluation with balanced contiguous temporal blocks,
  fold-local scaling, balanced training subsets, and a five-trial gap. The
  sub-03 imagination result is 32.7% versus 33.3% chance (three folds,
  p=0.565; null mean 33.3%); pictorial perception is 31.3% versus 33.3%
  chance (three folds, p=0.700; null mean 33.0%).
- Corrected perception epoch length from the old generic four seconds to the
  dataset's three seconds; a four-second epoch overlaps the following
  imagination onset by about 0.42-0.50 seconds in sub-03/ses-03.
- Added a paired perception-versus-imagination task control using contiguous
  pair blocks and a five-pair gap. It scored 66.7% versus 50% chance
  (p=0.005; null mean 50.3%). This is not three-class semantic decoding.
- Updated README and requirements draft with the pilot outcomes, split
  interpretation, dataset inventory discrepancies, preregistration caveat,
  evaluation rules, proposed hypotheses/models, limitations, and literature
  comparison. All current pilot scores are exploratory, not confirmatory.
- Reviewed Wilson et al. (2023) and Huang et al. (2024). Their reported
  perception-versus-imagination results are distinct from category decoding
  and are not directly comparable to this blocked pilot.

### Needs advisor review

- Approve the proposed analysis plan, fixed model set, success criteria,
  group-level inference, exact five-trial gap, and balanced-fold construction
  before confirmatory analyses. Resolve the `participants.tsv`/dataset
  README/paper participant-count discrepancy and data coverage.

## 2026-12-27 - Device-agnostic rewrite started

- Created branch `device-agnostic-rewrite` and committed the existing prototype unchanged as a checkpoint.
- Preserved the Muse 2 BrainFlow adapter as one acquisition adapter; added a mock and a common MNE Raw-facing adapter interface.
- Downloaded only ds004306 metadata and sub-03: dataset license is CC0 in `dataset_description.json`.
- Found a dataset/snapshot issue: sub-03's `.set` references `sub3_sess3.fdt`, but no matching `.fdt` was available in the downloaded snapshot. Real-raw loading now raises an explicit missing-external-data error.
- Verified from sub-03 event metadata: pictorial perception and imagination events use names such as `Perception_image_flower_c` and `Imagination_image_flower_c`; 124 EEG channels and 1024 Hz are recorded in the BIDS JSON.
- Added profile YAML settings for Muse 4, 5-channel, 14-channel, 8-channel, 19-channel, 32-channel, and full 124-channel simulations.
- Added profile-driven resampling, filtering, notch filtering, and reference handling; profile settings replace hard-coded EEG analysis settings.
- Added synthetic, leak-safe group-fold evaluation scaffolding and a closed-set class-to-image lookup.
- Kept all downloaded dataset files under `data/`, which remains excluded from git.
- An initial inventory reported 13 participant directories/records. A later
  audit found that local `participants.tsv` has 12 rows, the dataset README
  says 13, and Wilson et al. report 12 participants; this remains unresolved.
- Added a no-headset primary-dataset demo plan after confirming sub-03's preprocessed FIF derivatives and representative original stimulus images are listed in OpenNeuro.
- Updated the README and requirements draft to prioritize public EEG loading and class-to-image demonstration over Muse 2 acquisition.
- Implemented the primary-dataset demo: four-second pictorial task epochs, band-power features, scaled logistic regression, held-out class-by-complexity group folds, group-level permutation test, and an EEG/prediction/stimulus figure.
- The demo's figure uses the predicted class to show a representative original dataset image; it does not claim the exact stimulus identity.
- Ran the original sub-03 imagery demo: 150 trials (50/class), 22.7%
  out-of-fold accuracy and balanced accuracy versus 33.3% chance, permutation
  p=0.815 (199 permutations). This historical result has since been
  superseded because every original test fold contained one class.
- Rewrote the README as a complete project and demo guide, including exact setup/run steps, signal-to-image pipeline, score interpretation, data provenance, synthetic-test-only scope, implemented functionality, and limitations/missing work.
- Clarified that only the public ds004306 EEG/events/stimulus images enter the demonstration and reported metrics; synthetic signals remain confined to the mock adapter and unit-test fixtures.
- Removed the unused Muse 2-specific acquisition, capture command, tests, and BrainFlow dependency because no headset has been selected. The generic adapter interface and test-only mock remain.

### Needs advisor review

- `docs/requirements.md` was adjusted to specify the primary-dataset demo; advisor review remains needed for protocol and feasibility claims.
