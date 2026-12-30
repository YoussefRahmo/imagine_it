# Visual Mental-Imagery EEG System Requirements

**Status:** Draft for review; analysis plan and evaluation rules proposed below
for advisor approval before confirmatory evaluation.
**Version:** 0.2
**Purpose:** Establish an agreed, testable target for the dataset-first,
device-agnostic visual mental-imagery workflow.

## 1. Project summary

The system will first load public, labeled EEG and demonstrate an end-to-end
closed-set classifier that maps an EEG trial to a known category and stored
class image without requiring a headset. It may later record EEG from
supported acquisition devices.

The initial product is a **closed-set classifier with image lookup**. It will
not reconstruct arbitrary images, read unrestricted thoughts, or be presented
as a clinical or diagnostic system.

## 2. Scope

### In scope

- Public-dataset EEG loading and validation.
- Optional device acquisition through independent adapters.
- A controlled, cued mental-imagery collection protocol.
- Labeled, session-aware EEG datasets.
- Signal quality checks and reproducible preprocessing.
- Model training, evaluation, and saved model metadata.
- Live classification among configured categories.
- Display of a stored image associated with the predicted category.
- Reports that make the evaluation method and limitations visible.

### Out of scope for the first release

- Generating a novel image from EEG.
- Decoding arbitrary objects, scenes, sentences, or private thoughts.
- Clinical diagnosis, treatment, or safety-critical use.
- Claiming that performance generalizes to new people unless tested on people
  held out from training.
- Treating existing SSVEP flicker datasets as visual-imagery training data.

## 3. Definitions

- **Class/category:** One configured target such as `penguin`, `guitar`, or
  `flower` for the primary dataset.
- **Trial:** A defined task interval with a recorded cue, imagery period, and
  label.
- **Session:** A separate recording visit or recording block, identified so it
  can be kept wholly in training or evaluation.
- **Closed-set prediction:** A choice among categories represented in the
  trained model. It does not imply recognition of categories outside that set.
- **Abstention:** The system reports that it cannot make a sufficiently
  confident prediction rather than forcing a category.

## 4. Assumptions and constraints

1. The initial no-hardware demonstration uses Wilson et al.'s OpenNeuro
   `ds004306` pictorial imagination and perception data. Hardware is not
   required to run the demo.
2. The first model is intended to be **participant-specific**. Cross-person
   generalization is a separate research objective.
3. Each category will have multiple labeled trials, and each category maps to
   one or more user-supplied output images.
4. Future new-data collection requires an experimenter or approved protocol
   to supply the cue. During the imagery interval, the participant should not
   be looking at the target image; cue timing and visual presentation must be
   finalized during protocol design.
5. The primary dataset has only class and complexity in its BIDS event labels,
   not a unique picture ID. Exact repeated-picture grouping cannot be
   guaranteed from these labels alone.
6. The authors' preprocessed derivatives include full-montage cleaning and
   interpolation. Virtual low-channel results from those files are optimistic
   and do not model real consumer-device signal quality.

## 5. Functional requirements

Requirements marked **MUST** are required for the initial usable release.
**SHOULD** requirements may be deferred with a documented reason.

| ID | Priority | Requirement | Acceptance evidence |
|---|---|---|---|
| FR-01 | MUST | The operator can define a finite set of category IDs, human-readable names, and output image paths without editing model code. | A valid manifest loads; duplicate IDs, missing images, and invalid paths produce clear errors. |
| FR-02 | MUST | The public-dataset workflow loads EEG, events, and class-mapped images without physical hardware, and reports missing or incompatible files explicitly. | A no-headset end-to-end dataset demo makes a held-out prediction and creates a figure linking the EEG trial to the predicted class image. |
| FR-03 | MUST | The public-dataset workflow loads the selected pictorial imagination or perception trials as labeled MNE epochs and preserves their event metadata. New trial collection is a later feature. | A no-headset run loads the expected classes, task, complexity labels, event onsets, and sample counts from BIDS. |
| FR-04 | MUST | Evaluation uses group-wise splits rather than random trial splits, and records the grouping rule and random seed. | Repeating evaluation with the same seed reproduces the splits and predictions; no group appears in both train and test for a fold. |
| FR-05 | MUST | Each trial records its category label, participant/session identifiers, event times or sample indices, channel names, sampling rate, and relevant protocol/configuration metadata. | A saved dataset can be reopened and its metadata and trial alignment verified. |
| FR-06 | MUST | Raw recordings are retained separately from derived/filtered data; data-quality problems such as missing samples or invalid channels are surfaced and flagged. | Tests verify raw data is not overwritten and injected data gaps or invalid channel layouts are flagged or rejected. |
| FR-07 | MUST | The system validates datasets before training, including array dimensions, labels, class coverage, finite values, sample rate, and channel consistency. | Invalid fixtures fail with actionable errors; valid fixtures load successfully. |
| FR-08 | MUST | Preprocessing is explicit, reproducible, and identical between training and inference; its parameters are saved with the model. | A saved model reloads its preprocessing configuration and produces the same predictions for the same input. |
| FR-09 | MUST | The operator can train a model using only the configured training data and save the model together with class mapping, input shape, preprocessing, and software/configuration metadata. | A saved model can be loaded in a fresh process and correctly maps output indices back to category IDs. |
| FR-10 | MUST | Within-session evaluation uses contiguous, class-balanced temporal blocks and a gap. Where data permit, also report leave-one-session-out and leave-one-participant-out results. | The report identifies temporal blocks and session/participant IDs, proves no train/test overlap, and explicitly reports when available sessions/participants are insufficient for held-out evaluation. |
| FR-11 | MUST | Evaluation reports balanced accuracy, per-class results, confusion matrix, class counts, chance baseline, split definition, and uncertainty where estimable. | A report generated from a known fixture contains all required fields and identifies the evaluation split. |
| FR-12 | MUST | Live prediction accepts only data matching the model's required channels, sampling rate, and window shape; incompatible input fails explicitly. | Tests cover valid input and mismatched channels/rate/window cases. |
| FR-13 | MUST | The live workflow displays the stored image mapped to a predicted category and identifies the category to the operator. It must not describe image lookup as image generation. | An end-to-end test with a mock classifier selects the expected mapped image and category. |
| FR-14 | MUST | The live workflow supports abstention when confidence is below a configured threshold, rather than always showing a potentially misleading class result. | A low-confidence fixture yields an abstention state and does not report a confident class. |
| FR-15 | SHOULD | The project provides a simple baseline model alongside the selected deep-learning approach so the deep model's value can be assessed. | Evaluation reports both methods on the same held-out split, or documents why one is unavailable. |
| FR-16 | MUST | Collection, training, evaluation, and prediction runs record enough configuration and software-version information to reproduce or explain the run. | A run record contains the dataset/model identifiers, parameters, random seeds where used, and version information. |
| FR-17 | MUST | User-facing commands and reports distinguish a software success (the pipeline ran) from scientific success (the model generalizes). | Documentation and output labels make no accuracy or feasibility claim unless supported by the held-out evaluation. |

## 6. Non-functional requirements

| ID | Priority | Requirement | Acceptance evidence |
|---|---|---|---|
| NFR-01 | MUST | **Scientific validity:** Primary evaluation must prevent trial/session leakage and show class imbalance and chance performance. | Evaluation tests and report satisfy FR-10 and FR-11. |
| NFR-02 | MUST | **Data privacy:** EEG is treated as sensitive personal data. It is stored locally by default, uses participant codes rather than names in routine filenames/reports, and is not uploaded without explicit authorization. | Review confirms no automatic external upload and that participant names are not required in the data schema. |
| NFR-03 | MUST | **Consent and ethics:** Data collection must be used only under the institution's applicable consent and ethics process. The software must not imply that consent or ethics approval is supplied by the code. | Collection documentation identifies the operator's responsibility and required approvals before collecting research-participant data. |
| NFR-04 | MUST | **Reliability:** Hardware disconnects, incomplete trials, malformed files, and model-load errors must be visible; they must not be silently converted into successful results. | Tests inject representative failures and verify explicit error/status behavior and resource cleanup. |
| NFR-05 | MUST | **Data integrity:** Raw input and derived datasets must be distinguishable, with acquisition and preprocessing metadata sufficient to trace how a model's input was produced. | Dataset inspection provides the raw/derived status and processing configuration. |
| NFR-06 | MUST | **Reproducibility:** Training/evaluation randomness and configuration are recorded; a documented environment setup is available. | Re-running a deterministic test fixture with the same seed/configuration yields the same split and equivalent metrics within defined numeric tolerance. |
| NFR-07 | MUST | **Maintainability:** Acquisition, experiment protocol, dataset handling, modeling, and presentation code must remain separable so each part can be tested and changed independently. | Automated tests can exercise acquisition and data/model components independently, without requiring a physical headset for every test. |
| NFR-08 | MUST | **Usability:** An operator can follow the collection and live-prediction instructions without needing to infer trial timing, data location, or failure state. | A new operator completes a documented test run using the instructions and can identify incomplete/failed runs. |
| NFR-09 | MUST | **Compatibility:** The supported OS, Python version, dataset-loading method, and dependency versions are documented and tested. | A clean supported environment can install dependencies and pass automated tests; physical hardware support is optional and recorded separately. |
| NFR-10 | MUST | **Performance transparency:** Acquisition loss, processing time, prediction-window duration, and end-to-end latency are measured and reported during validation. No real-time latency target is claimed before measuring the selected pipeline and hardware. | A validation run records these measurements; a target is agreed and added before release if a specific response-time promise is required. |
| NFR-11 | SHOULD | **Extensibility:** Adding a category or changing its output image should not require changing model architecture code. | A new valid manifest entry is accepted and appears in data/model label mapping without source edits. |

## 7. Acceptance gates and definition of done

The project has two distinct kinds of success:

1. **Software acceptance:** The supported workflow can acquire or load data,
   validate it, train/evaluate a model, save/load the model, and make/display a
   prediction while meeting the functional and non-functional requirements.
2. **Research feasibility:** On a protocol agreed in advance, the model
   performs meaningfully above the chance baseline on sessions not used for
   training, with uncertainty and per-class performance reported.

The second gate must not be replaced by a successful demo on training data.
The advisor/research team must agree on the minimum useful score, confidence
interval/statistical criterion, number of sessions/participants, and intended
generalization claim **before** the confirmatory data is collected. Those
values are deliberately marked TBD rather than invented here. If the research
gate is not met, the software can still be technically complete, but the
project must report that the selected setup did not demonstrate reliable
decoding.

## 8. Suggested lifecycle

### Recommended approach: stage-gated waterfall with an early feasibility spike

A strict, one-pass waterfall is risky for this project: the key signal and
model assumptions are empirical, and failure discovered only after full
implementation would be expensive. A stage-gated waterfall is still a good
fit for agreeing scope and producing reviewable deliverables, provided the
highest-risk acquisition/feasibility question is tested early and phases can
return to requirements or design when evidence requires it.

| Phase | Deliverable | Exit gate |
|---|---|---|
| 0. Feasibility and research protocol | Verified public-dataset files, event labels, target classes, risks, and research/ethics constraints. | Advisor agrees the research question and evaluation plan are worth testing; no claim that classification is already feasible. |
| 1. Requirements | Reviewed and approved version of this document, including class set, operating platform, target user, privacy, and scientific success criteria. | Open decisions are resolved or assigned an owner/date. |
| 2. System and experiment design | Architecture, trial protocol, data schema, image manifest, preprocessing plan, evaluation split, and UI workflow. | Design review checks every MUST requirement has a planned implementation and test. |
| 3. Vertical prototype / pilot | Public-dataset loader, no-headset EEG-to-class-to-image demo, quality checks, and grouped baseline evaluation. | Dataset trials can be loaded and evaluated without silent loss; feasibility evidence is reviewed before new data collection. |
| 4. Full implementation | Collection, dataset validation, training, session-aware evaluation, model persistence, live prediction, image lookup, and reports. | Requirement-to-test traceability is complete; automated and integration tests pass. |
| 5. Verification and validation | System test report, operator trial, hardware test, measured latency/data quality, and research evaluation. | Software requirements pass; scientific claims match held-out evidence and limitations are documented. |
| 6. Release and maintenance | Versioned release, setup guide, known limitations, data handling guidance, and change log. | A clean installation reproduces the documented workflow. |

At each gate, changes prompted by evidence should be handled as controlled
updates to requirements/design, rather than hidden scope changes. If the pilot
shows the available task, data quality, or evaluation design cannot support
the research target, the team should revisit the protocol or claim before
investing in full implementation.

## 9. Decisions to resolve before implementation

1. What exact categories and how many categories are in the first experiment?
2. Is the first release personalized to one participant, or must it generalize
   to unseen participants? The recommended first target is personalized,
   session-held-out performance.
3. Who gives the cue, what imagery duration/rest duration is used, and how are
   visual, auditory, eye-movement, and muscle artifacts controlled?
4. How many sessions and trials per category are feasible, and what is the
   participant recruitment plan?
5. What minimum held-out performance and uncertainty criterion would count as
   useful to the research team?
6. What operating system, connection path, and deployment environment must be
   supported?
7. Where will research data be stored, who can access it, how long is it kept,
   and what consent/ethics approvals apply?
8. Should the output be one fixed picture per category, or should each
   category map to a selectable set of pictures?

Until these decisions are approved, implementation should use configurable
values and synthetic/mock data for software tests, and must not present any
model score as evidence of generalizable imagery decoding.

## 10. Proposed analysis plan (advisor review required)

This plan is a proposal to freeze the research questions, hypotheses, and
models before confirmatory analysis. Results already produced from sub-03 are
exploratory pilot results, not preregistered or confirmatory findings.
Do not change model families, class definitions, success criteria, or split
rules after inspecting further test results. If the plan needs revision,
record the change and its rationale before collecting or evaluating
confirmatory data.

### Research questions

- **Q1:** Can the picture category be decoded from EEG during pictorial
  perception (positive control)?
- **Q2:** Can the category be decoded during pictorial imagination, and how
  reliably does performance generalize across participants?
- **Q3:** How do accuracy and headset design (channel count and location)
  relate, using perception data where signal exists?
- **Q4:** Does a model trained on perception transfer to imagination?

### Hypotheses and proposed success criteria

- **H1:** Perception decoding is above chance for most participants; test the
  group-level result at alpha = 0.05.
- **H2:** Imagination decoding is above chance at group level using the same
  group test. Near-chance performance is a valid reportable outcome.
- **H3:** Accuracy drops as channels are reduced; posterior channels carry
  most of the signal.
- **H4:** Perception-to-imagination transfer is above chance (exploratory).

The advisor/research team must approve how “most participants” and the
group-level test are operationalized, including the confidence interval,
missing-session handling, and multiplicity policy. Do not infer success from
a single participant/session.

### Fixed model set

For the stimulus-locked perception positive-control round, use only this
predeclared model set; do not add models in response to observed test scores:

1. Flattened, stimulus-locked time-domain amplitudes with fold-local scaling
   and either regularized logistic regression or shrinkage LDA.
2. xDAWN covariance features, Riemannian tangent-space mapping, and
   regularized logistic regression.
3. A small EEGNet is deferred; it is not part of this fixed round.

The fixed candidate windows, model parameters, channel sets, and nested
selection procedure are recorded in `docs/analysis_plan_locked.md`.
All window, channel, model, and regularization choices are made using
nested blocked cross-validation inside the development participants only.
The existing band-power baseline remains a previous exploratory analysis and
is not part of the perception positive-control decision.

The positive control passes only if the development-participant mean
perception balanced accuracy is above 1/3 by a one-sided one-sample test at
alpha = 0.05. If it does not pass after this one fixed round, stop: report
that category decoding was not demonstrated with this data/pipeline, list
the checks performed, and do not proceed to new-feature imagination or
confirmatory scoring.

## 11. Fixed evaluation rules (advisor review required)

These rules are intended to remain fixed once approved:

- Report 1/3 chance for every three-class result; include trial counts per
  class, fold count, and exact split definition beside every accuracy.
- Primary within-participant folds hold out contiguous blocks of trials in
  recording order. Each fold must have all classes in equal proportions in
  both train and test. Leave a gap of trials between train and test blocks to
  reduce leakage from slow temporal drift.
- Also report leave-one-session-out for participants with two sessions and
  leave-one-participant-out across participants.
- If picture identity can be recovered, keep all repeats of a picture in one
  fold. If identity cannot be recovered, state that limitation.
- Fit scaling, feature selection, CSP, interpolation, and hyperparameter
  selection using training-fold data only.
- Report per-participant results, group mean and 95% confidence interval,
  per-class results, per-complexity results, and a permutation test using the
  same split as the observed analysis. Always report the permutation-null
  mean; a mean far from chance indicates split bias.
- Treat differences of a few percentage points cautiously with 24-50 trials
  per class. Report uncertainty rather than over-interpreting small changes.
- A near-chance result is valid. Report it honestly; do not search models
  until one exceeds chance.
- Label every result as perception or imagination. Imagination follows
  perception of the same picture, so time-resolved analysis must assess
  possible leftover perception activity.
- Never present seen-image results as evidence of imagery decoding.

The current pilot implementation uses a five-trial gap because the study
organizes task trials in blocks of five. This exact gap and the number/minimum
size of balanced folds still require advisor approval. The pilot scores
already generated are exploratory and must not be described as confirming
these hypotheses.

## 12. Current pilot findings and unresolved data audit

- The old sub-03 imagination score (22.7%) used nine test folds, each
  containing only a single class. A 199-permutation shuffled-label diagnostic
  had mean accuracy 32.9% (SD 4.8%), near 33.3% chance. This does not support
  the claim that the old null mean was clearly below chance, but the split
  still violates the balanced-fold rule.
- With balanced contiguous blocks and a five-trial gap, sub-03 imagination
  scored 32.7% versus 33.3% chance (three folds; 199-permutation p = 0.565;
  null mean 33.3%). Pictorial perception scored 31.3% versus 33.3% (three
  folds; p = 0.700; null mean 33.0%). These are one-session pilot outcomes.
- A separate paired perception-versus-imagination task control scored 66.7%
  versus 50% chance (five contiguous pair folds, five-pair gap; p = 0.005;
  null mean 50.3%). Wilson et al. report an average 77% across visual
  participant-sessions and 66% for sub-03/ses-03 with stratified five-fold
  cross-validation over 50 iterations. This pilot is broadly similar for
  sub-03 but is not an exact reproduction of their split/model.
- Wilson et al. report 12 participants and 15 participant-sessions, whereas
  the local dataset README says 13 participants and local `participants.tsv`
  lists 12 IDs. This discrepancy remains unresolved. The local download has
  three event sessions, but only sub-03/ses-03 has its preprocessed FIF
  derivative. The three local raw `.set` files all lack companion `.fdt`
  files.
- Pictorial perception and imagination onsets are separated by about
  3.42-3.50 seconds in sub-03/ses-03. Perception lasts three seconds and
  imagination four seconds; the previous generic four-second perception
  epoch overlapped the subsequent imagination onset. The current loader now
  uses task-specific durations.
- The 2024 Huang and Chang paper reports a different task: binary perception
  versus imagination classification, not three-way semantic-category
  decoding. It reports 94.9% mean accuracy for pictorial trials. It evaluates
  multiple k-fold settings but does not establish block-, pair-, session-, or
  participant-disjoint folds in the described methods; paired same-picture
  trials may therefore cross folds. Its score is not directly comparable to
  this project's category-decoding question.

### References for advisor review

- Wilson et al. (2023), [dataset paper](https://doi.org/10.1038/s41597-023-02287-9).
- Huang et al. (2024), [A Spatio-Temporal Capsule Neural Network with
  Self-Correlation Routing for EEG Decoding of Semantic Concepts of
  Imagination and Perception Tasks](https://doi.org/10.3390/s24185988),
  *Sensors*, 24(18), 5988.

## 13. Needs advisor review

- This revision replaces the earlier proposed band-power/CSP/EEGNet model
  sequence for the first perception-control round with time-domain amplitudes,
  shrinkage LDA/logistic regression, and xDAWN/Riemannian features. EEGNet is
  explicitly deferred.
- The proposed split keeps previously examined participants (`sub-03` and
  `sub-015`) in development, then samples two more development participants
  using seed 42. Confirmatory participants remain unopened until the plan is
  committed and tagged.
- Approve the five-trial outer/inner temporal gap, the one-sided group test,
  the above-chance-only success criterion, and the participant reservation
  rationale before confirmatory data are accessed.
