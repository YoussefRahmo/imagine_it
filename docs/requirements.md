# VISTA-EEG Software and Research-Pipeline Requirements

**Status:** Engineering requirements draft; these requirements do not
authorize confirmatory analysis or override a dataset-specific locked plan.
**Version:** 0.3
**Purpose:** Define testable requirements for VISTA-EEG's offline,
reproducible EEG research pipeline and dataset-first demonstration.

## 1. Project summary

VISTA-EEG investigates semantic category decoding from viewed-image EEG,
held-out-image generalization, cross-dataset perception transfer, and
exploratory imagined-image content decoding. The software loads supported
public datasets or documented derivatives, constructs trial metadata,
preprocesses and splits data, trains/evaluates models, and saves auditable
results. A dataset-first closed-set classifier/image-lookup demonstration is
one software deliverable, not evidence that semantic or imagery decoding
works.

Scientific findings may be null or inconclusive. Reports must distinguish
software execution from evidence of generalization and must not overstate
what a dataset's labels or split support.

## 2. Scope

### In scope

- Public-dataset EEG loading and validation.
- Dataset loaders for supported public datasets and documented derivatives.
- Trial metadata, verified event-to-label mappings, and explicit exclusions.
- Reproducible preprocessing, feature extraction, grouped split manifests,
  training, evaluation, permutation controls, and report artifacts.
- Logistic-regression baseline and EEGNet; optional EEG-to-visual-embedding
  alignment after the core pipeline is trustworthy.
- Classification and image-retrieval evaluation where supported by verified
  stimulus identity/embedding metadata.
- A no-headset closed-set demo with stored-image lookup, clearly separated
  from image reconstruction and scientific claims.
- Documentation, tests, and result records that expose method limitations.

### Out of scope

- Generating a novel image from EEG.
- Decoding arbitrary objects, scenes, sentences, or private thoughts.
- Clinical diagnosis, treatment, or safety-critical use.
- Real-time brain-computer-interface claims or real-time deployment.
- Treating SSVEP flicker datasets as visual-imagery training data.
- Adding a third dataset without a predeclared research gap and scope review.

## 3. Definitions

- **Class/category:** One configured target such as `penguin`, `guitar`, or
  `flower` for the primary dataset.
- **Trial:** A dataset-defined EEG interval associated with an event marker
  and label. An event marker is not assumed to equal the physical display
  onset unless verified.
- **Session:** A separate recording visit or recording block, identified so it
  can be kept wholly in training or evaluation.
- **Group:** The independent identity unit required by a claim, such as
  participant, session, image, or concept. The split unit must match the
  generalization claim.
- **Held-out-image evaluation:** An evaluation in which image identities
  (including repeated copies/trials when identifiable) do not cross the
  train/test boundary. It is distinct from image-ID classification.
- **Closed-set prediction:** A choice among categories represented in the
  trained model. It does not imply recognition of categories outside that set.

## 4. Assumptions and constraints

1. The dataset-first demo uses OpenNeuro `ds004306`; its current three-class
   results are preliminary and the locked v2 sanity gate failed.
2. Confirmatory ds004306 perception, imagery, and transfer analyses remain
   paused under the advisor decision in
   [`decisions.md`](./decisions.md). General pipeline work must not tune
   against ds004306 outcomes.
3. THINGS-EEG2 development may proceed separately using fixed,
   leakage-resistant splits. Its local availability, release metadata,
   stimulus mapping, and license still require verification; see
   [`data-inventory.md`](./data-inventory.md).
4. The local ds004306 event tables provide category and complexity labels but
   no unique picture ID. Picture-held-out evaluation is not established for
   this dataset from these event tables alone.
5. The ds004306 input is an author-preprocessed full-montage derivative.
   Historical filter/interpolation provenance is incomplete; virtual channel
   subsets do not represent performance on consumer hardware.
6. Any future participant recruitment or data collection requires the
   institution's applicable consent and ethics process. It is not part of
   the current software acceptance criteria.

## 5. Functional requirements

Requirements marked **MUST** are required for the initial usable release.
**SHOULD** requirements may be deferred with a documented reason.

| ID | Priority | Requirement | Acceptance evidence |
|---|---|---|---|
| FR-01 | MUST | The operator can define a finite set of category IDs, human-readable names, and output image paths without editing model code. | A valid manifest loads; duplicate IDs, missing images, and invalid paths produce clear errors. |
| FR-02 | MUST | Dataset loaders support the declared dataset/release and raw or documented-derivative inputs, and report missing or incompatible files explicitly. | Dataset-specific fixtures load expected metadata; missing required files or unsupported inputs fail with actionable errors. |
| FR-03 | MUST | Event mapping produces aligned trial metadata for dataset, participant, session, stimulus/image identity when available, condition, category, event code, and timing. | Verified event examples map to expected labels; missing or inconsistent required metadata produces an explicit error. |
| FR-04 | MUST | Split generation is reproducible, grouped by the identity relevant to the claim, and saves a split manifest. | A fixed seed reproduces the manifest; image/concept or participant groups required by the experiment do not cross partitions. |
| FR-05 | MUST | Each trial record preserves labels, participant/session, event times/sample indices, channel names/order, sampling rate, and relevant protocol/configuration metadata. | A saved trial table can be reopened and checked against source event rows and signal shape. |
| FR-06 | MUST | Raw recordings remain unmodified and separate from derived data; data-quality problems and trial exclusions are explicitly recorded. | Tests verify raw input is unchanged and invalid channels, missing samples, or epoch drops fail or produce a documented exclusion. |
| FR-07 | MUST | The pipeline validates array dimensions, labels, class coverage, finite values, sample rate, channel order, and dataset-specific assumptions before training. | Invalid fixtures fail with actionable errors; valid fixtures pass validation. |
| FR-08 | MUST | Preprocessing and feature extraction are configurable and reproducible; every learned transform is fitted on training data only. | Tests detect train/test fitting leakage and verify saved preprocessing parameters reproduce features. |
| FR-09 | MUST | The operator can train a model using only the configured training data and save the model together with class mapping, input shape, preprocessing, and software/configuration metadata. | A saved model can be loaded in a fresh process and correctly maps output indices back to category IDs. |
| FR-10 | MUST | Evaluation uses the same saved split manifests for comparable models and never uses a held-out test partition for model selection, early stopping, or preprocessing fit. | Tests verify model split identity and target-test isolation; run records identify train/validation/test groups. |
| FR-11 | MUST | Classification reports balanced accuracy, macro-F1, confusion matrix, class counts, chance baseline, participant-level results, uncertainty where estimable, and permutation controls. Retrieval reports Recall@1, Recall@5, median rank, candidate pool, and protocol-specific chance. | A report from a known fixture has the required metric fields, grouping unit, and candidate-pool definition. |
| FR-12 | MUST | Cross-dataset evaluation uses source training data only for fitting and keeps target test data out of preprocessing fit, tuning, and early stopping. | A target-isolation test fails if target-test features or labels enter a fit/selection call. |
| FR-13 | MUST | The dataset-first demo may display a stored representative class image after closed-set classification, and must clearly distinguish class lookup from image retrieval or reconstruction. | A test fixture maps the predicted category to its configured image and the report labels the output as class-level lookup. |
| FR-14 | MUST | The pipeline saves configuration, seed, software versions, split manifest, model/checkpoint, predictions, metrics, and logs for each experiment run. | A run bundle can be reopened and its configuration, split, and output shapes validated. |
| FR-15 | MUST | The core model sequence includes log-band-power plus regularized logistic regression and EEGNet; EEG-to-visual-embedding alignment is optional and follows the core models. | Logistic regression and EEGNet run on the same eligible saved split; unavailable models or unsupported input shapes fail explicitly. |
| FR-16 | MUST | Preprocessing, training, evaluation, and reporting runs record enough configuration and software-version information to reproduce or explain the run. | A run record contains dataset/model identifiers, parameters, random seeds where used, and version information. |
| FR-17 | MUST | Report generation produces reproducible tables/figures and distinguishes observed findings, null/inconclusive results, limitations, and software execution status. | Rebuilding a report from a saved run yields the required result fields and makes no unsupported generalization claim. |
| FR-18 | MUST | The pipeline supports grouped label permutations that preserve the experiment's relevant grouping structure and documents whether model selection is repeated. | Unit tests verify permutation grouping, fixed-fold behavior, and the reported null definition. |

## 6. Non-functional requirements

| ID | Priority | Requirement | Acceptance evidence |
|---|---|---|---|
| NFR-01 | MUST | **Scientific validity:** Primary evaluation must prevent trial/session leakage and show class imbalance and chance performance. | Evaluation tests and report satisfy FR-10 and FR-11. |
| NFR-02 | MUST | **Data privacy:** EEG is treated as sensitive personal data. It is stored locally by default, uses participant codes rather than names in routine filenames/reports, and is not uploaded without explicit authorization. | Review confirms no automatic external upload and that participant names are not required in the data schema. |
| NFR-03 | MUST | **Consent and ethics:** Data collection must be used only under the institution's applicable consent and ethics process. The software must not imply that consent or ethics approval is supplied by the code. | Collection documentation identifies the operator's responsibility and required approvals before collecting research-participant data. |
| NFR-04 | MUST | **Reliability:** Missing metadata, incomplete epochs, malformed files, and model errors must be visible; no silent trial drops or success-shaped fallbacks are allowed. | Tests inject representative failures and verify explicit errors/status and recorded exclusions. |
| NFR-05 | MUST | **Data integrity:** Raw input and derived data are distinguishable, with source identity and preprocessing metadata sufficient to trace model inputs. | Dataset inspection reports raw/derivative status, source hashes or identities, and preprocessing configuration where available. |
| NFR-06 | MUST | **Reproducibility:** Training/evaluation randomness and configuration are recorded; a documented environment setup is available. | Re-running a deterministic test fixture with the same seed/configuration yields the same split and equivalent metrics within defined numeric tolerance. |
| NFR-07 | MUST | **Maintainability:** Dataset handling, preprocessing, split generation, modeling, evaluation, and reporting remain separable and independently testable. | Automated tests exercise pipeline components independently and do not require a physical headset. |
| NFR-08 | MUST | **Usability:** An operator can follow documented data, configuration, experiment, and reproduction instructions without inferring paths, timing, split rules, or failure state. | A documented test run identifies required inputs, outputs, and expected failure states. |
| NFR-09 | MUST | **Compatibility:** The supported OS, Python version, dataset-loading method, and dependency versions are documented and tested. | A clean supported environment can install dependencies and pass automated tests; physical hardware support is optional and recorded separately. |
| NFR-10 | MUST | **Runtime transparency:** Data size, compute requirements, and runtime/memory limitations are documented for reproducible offline experiments. No real-time latency target is claimed. | A representative run records elapsed time and resource constraints; limits are reported rather than silently changing analysis scope. |
| NFR-11 | SHOULD | **Extensibility:** Adding a category or changing its output image should not require changing model architecture code. | A new valid manifest entry is accepted and appears in data/model label mapping without source edits. |

## 7. Acceptance gates and definition of done

The project has distinct software and scientific outcomes:

1. **Software acceptance:** The supported offline workflow can load and
   validate supported data, create auditable metadata and grouped splits,
   train/evaluate models, save run artifacts, and produce a report.
2. **Scientific outcome:** The predeclared analysis may support above-chance,
   null, or inconclusive findings. Software acceptance does not depend on
   achieving a positive scientific result.

Do not replace held-out evaluation with a successful training/demo run.
Dataset-specific hypotheses and decision rules belong in a versioned analysis
plan. The current ds004306 v2 gate failed and confirmatory ds004306 analyses
remain paused under the advisor decision; these requirements do not reopen
that work.

## 8. Suggested lifecycle

### Recommended approach: stage-gated waterfall with an early feasibility spike

A strict, one-pass waterfall is risky for this project: the data and
evaluation assumptions are empirical, and failure discovered only after full
implementation would be expensive. A stage-gated approach is a good fit for
agreeing scope and producing reviewable deliverables, provided each
high-risk data/evaluation question is addressed only within its authorized
dataset and protocol boundary.

| Phase | Deliverable | Exit gate |
|---|---|---|
| 0. Data and protocol audit | Verified dataset inventory, event/label mapping, data boundary, risks, and protocol status. | Unknowns are recorded; no unapproved analysis is run. |
| 1. Requirements and design | Reviewed requirements, data schema, preprocessing/split design, model sequence, and test plan. | Every MUST requirement has planned implementation and acceptance evidence. |
| 2. Pipeline foundation | Loaders, metadata validation, preprocessing, group-disjoint splits, manifests, and synthetic tests. | Mapping, shape, overlap, reproducibility, and train-only-fit checks pass. |
| 3. Dataset-specific development | THINGS-EEG2 held-out-image development and other explicitly authorized non-confirmatory tasks. | Fixed splits and dataset boundary are documented; no cross-dataset claim is made from single-dataset work. |
| 4. Models and evaluation | Logistic baseline, EEGNet, optional alignment model, metrics, permutation controls, and run bundles. | Comparable models share manifests; no test partition is used for tuning. |
| 5. Reporting and validation | Report-ready tables/figures, limitations, software tests, and scientific results. | Claims match the evaluated unit, split, and evidence; null and inconclusive outcomes are reported. |
| 6. Release and maintenance | Versioned software, setup/reproduction guide, data-handling guidance, and change log. | A clean installation reproduces the documented software workflow. |

At each gate, changes prompted by evidence should be handled as controlled
updates to requirements/design, rather than hidden scope changes. If the pilot
shows the available task, data quality, or evaluation design cannot support
the research target, the team should revisit the protocol or claim before
investing in full implementation.

## 9. Use cases

1. Run a configured dataset/task experiment and save its complete run bundle.
2. Compare logistic regression and EEGNet using the same eligible split
   manifest.
3. Evaluate held-out image identities on THINGS-EEG2 without image-ID
   classification or identity leakage.
4. Run a source-to-target transfer evaluation without fitting or tuning on
   target-test data, but only after the dataset-specific protocol and data
   access are authorized.
5. Reproduce a saved run and generate report-ready metrics and figures.

## 10. Minimum test and acceptance evidence

- Manually verified event-to-label examples and explicit errors for missing
  or inconsistent metadata.
- Group-disjoint split checks, saved-manifest determinism, and no prohibited
  overlap between training, validation, and test identities.
- Tests showing scalers and learned preprocessing fit training data only.
- Tests for signal/output shapes, class dimensions, finite values, and
  explicit handling of dropped or invalid trials.
- Fixed-seed reproducibility for split generation and core metrics.
- Permutation tests that preserve the declared group structure and document
  whether model selection is repeated per permutation.
- A target-test isolation test for cross-dataset transfer.
- Synthetic fixtures for pipeline behavior; synthetic scores must never be
  presented as dataset findings.
- Report-bundle checks for configuration, software versions, seed, split
  manifest, predictions, metrics, and logs.

## 11. Analysis-plan boundary and current status

Dataset-specific hypotheses, event mappings, preprocessing, split rules,
permutations, stopping criteria, and access authorization belong in the
versioned analysis plan and dataset inventory—not in this general software
requirements document.

The active ds004306 guard remains `analysis-plan-v2`. Its development sanity
gate failed and confirmatory ds004306 perception, imagery, and transfer
analyses remain paused under the advisor decision in
[`decisions.md`](./decisions.md). This document does not authorize rerunning
the gate or opening confirmatory data. Any approved revised ds004306
procedure must be separately versioned, declared before results are
inspected, and reported separately from the preserved v2 result.

THINGS-EEG2-only engineering may proceed under fixed,
leakage-resistant splits after its source release, labels, and image-identity
metadata are verified. Such development is not cross-dataset transfer.

## 12. Review and remaining decisions

- Confirm the final supported dataset releases and which loaders are required
  for the software milestone.
- Verify the THINGS-EEG2 source, license, participant/session inventory,
  event mapping, and official train/test structure before using it.
- Specify the image candidate pool and repetition aggregation for any
  retrieval experiment.
- Approve dataset-specific statistical thresholds and permutation procedures
  in the relevant versioned analysis plan before evaluation.
- Keep new data collection, physical-device support, and live prediction out
  of the current core acceptance scope unless separately approved.

Near-chance, null, and inconclusive scientific outcomes are acceptable
deliverables when the data, split, controls, and interpretation are sound.
