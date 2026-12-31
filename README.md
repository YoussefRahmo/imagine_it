# Imagine_it: Real-Data EEG-to-Image Lookup Demo

Imagine_it is a research prototype that takes a labeled EEG trial from the
public OpenNeuro `ds004306` dataset, predicts one of three known categories
(penguin, guitar, or flower), and displays a stored dataset image from the
predicted category. The main demonstration runs without a headset by using
the dataset's recorded EEG.

This is **closed-set classification followed by image lookup**. It is not
image reconstruction, unrestricted thought reading, or evidence that EEG can
reliably identify what a person imagines. A successful software run only
means the pipeline completed; scientific usefulness depends on held-out
results, and the current result does not show reliable above-chance decoding.

## Important: which data are used

- **The demonstration and the scores reported below use real ds004306 data.**
  The EEG, event labels, and representative images come from the public
  dataset. The demo does not use synthetic EEG, labels, trials, or stimulus
  images.
- Synthetic EEG is present only in `MockAcquisition` and small unit-test
  fixtures. These support software testing without downloading the dataset or
  connecting a device. They are not called by the primary-dataset demo and
  are never used to calculate the reported real-data result.
- `data/` and `results/` are ignored by Git. Downloaded participant data and
  generated figures stay local unless you deliberately share them.

## What happens in the demo

The primary workflow is:

1. Read one participant/session's BIDS event table and the authors'
   preprocessed EEG FIF derivative.
2. Keep pictorial events for the selected task (`imagination` or
   `perception`) and the three configured classes.
3. Use each event onset to extract an epoch matching the dataset protocol:
   three seconds for pictorial perception and four seconds for pictorial
   imagination. The demo resamples these epochs to 256 Hz.
4. Calculate log power in four frequency bands (delta 1-4 Hz, theta 4-8 Hz,
   alpha 8-13 Hz, beta 13-30 Hz) for each channel.
5. Use class-balanced contiguous recording-order blocks as test folds, with a
   five-trial gap around each held-out block. Downsample the training portion
   within each fold to equal class counts, and fit the scaler and regularized
   logistic-regression classifier on training trials only.
6. Compare balanced accuracy with a block-preserving shuffled-label test and
   report the mean null accuracy.
7. Select a representative original dataset image for the predicted class and
   plot it next to the held-out EEG example. This is a **class-level lookup**,
   not recovery of the particular picture seen or imagined.

The EEG supplied to this workflow is already an author-preprocessed
derivative. The demo does not run a new raw-signal artifact-removal pipeline.
The separate device-profile preprocessing utilities are prototype scaffolding
and are not used to produce the primary-demo metrics.

## Earlier real-data pilot result

The current run uses `sub-03`, `ses-03`, and the ds004306 v1.0.1 snapshot.
It uses the same band-power/logistic-regression baseline for both tasks, with
task-appropriate epoch lengths and the blocked split described below.

| Task / measure | Result |
|---|---:|
| Imagination: accuracy / balanced accuracy | 32.7% / 32.7% |
| Imagination: 3-class chance | 33.3% |
| Imagination: folds / gap | 3 balanced contiguous folds / 5 trials |
| Imagination: shuffled-label null mean / p | 33.3% / 0.565 (199 permutations) |
| Perception: accuracy / balanced accuracy | 31.3% / 31.3% |
| Perception: 3-class chance | 33.3% |
| Perception: folds / gap | 3 balanced contiguous folds / 5 trials |
| Perception: shuffled-label null mean / p | 33.0% / 0.700 (199 permutations) |
| Binary perception-vs-imagination control | 66.7% vs 50% chance; p = 0.005; null mean 50.3% |

The three-class tasks each use 150 trials (50/class). Accuracy is the
proportion of correct trial predictions; balanced accuracy is mean per-class
recall. Here they match because the evaluated class counts are equal. The
permutation p-value is the fraction of null scores at least as large as the
observed score, with the standard plus-one correction; it is not the
probability that the model is correct. Null means are reported to check that
the split does not itself depress chance performance.

Neither three-class result provides evidence of category decoding above
chance. The perception result also does not support the proposed positive
control on this one participant/session. The binary task control is above
chance and close to Wilson et al.'s 66% result for this participant/session,
but it is a different task (perception versus imagination, not three-way
category decoding) and uses a stricter blocked split. This is a useful
pipeline check, not a successful semantic-imagery result. There are no
participant-level confidence intervals yet.

### Why the earlier 22.7% score was replaced

The original nine-fold split held out one class-by-complexity group at a time.
Each test fold therefore contained trials from only one class, which violates
the required class-balanced test-fold design. In a 199-permutation diagnostic
using the same old folds, the shuffled-label mean accuracy was **32.9%**
(SD 4.8%; 5th-95th percentiles 25.3%-41.3%), close to 33.3% chance. This does
**not** support the specific hypothesis that the split's null mean was
clearly below chance. The original 22.7% score is nevertheless not retained
as a valid primary result because its folds were not class balanced.

The replacement split holds out contiguous windows in recording order. Each
test window has equal counts from all three classes. A five-trial gap on each
side of the held window is excluded from training; training trials are then
downsampled to equal class counts. For sub-03, this produces three test
windows with six, twenty, and twenty-four trials per class, respectively.
The analysis uses all 150 trials for scoring. It remains limited to one
participant/session and cannot isolate repeated pictures because the event
labels lack unique picture IDs.

The Stage 0 JSON audit found that `participants.tsv` has 12 rows, while the
dataset's own README says 13 participants. The OpenNeuro v1.0.1 file tree has
12 participant folders and 15 event sessions, matching Wilson et al.'s
12-participant, 15-session report; the dataset README appears stale. The
remote inventory lists event and preprocessed FIF coverage by participant in
[`docs/data-inventory.md`](./docs/data-inventory.md). The initial pilot
download included only sub-03/ses-03; the later development-only download
includes the five sessions listed in the time-domain preflight below. Raw
`.set` files are not used, and missing `.fdt` companions do not affect the
preprocessed-FIF workflow. Event sample values in the audited development
tables exactly match onset multiplied by the 1024 Hz recording rate.

## Locked time-domain development preflight

This is a separate, later-stage analysis using only the fixed development
participants: `sub-03/ses-03`, `sub-010/ses-01`, both sessions of `sub-015`,
and `sub-018/ses-01`. It uses real OpenNeuro ds004306 v1.0.1 EEG only; no
synthetic analysis data are used. Each cached perception epoch contains
124 EEG channels and 225 samples from -0.5 to 3.0 seconds at 64 Hz. The
prespecified posterior selection contains 39 channels.

The analysis plan is locked at `analysis-plan-v2`. Before H1/H2 category
scoring, each session must pass the binary positive control (>=0.85), keep
baseline category and both sequence-only scores inside their own 5th-95th
permutation intervals, and contribute to a group gate requiring at least
three of four development participants.

The post-tag rerun produced these session checks:

| Participant/session | Baseline BA [null 5th-95th] | Linear order BA [null 5th-95th] | Combined sequence BA [null 5th-95th] | Baseline vs stimulus BA | Eligible |
|---|---:|---:|---:|---:|---|
| sub-03/ses-03 | 0.403 [0.271-0.394] | 0.300 [0.308-0.367] | 0.250 [0.278-0.381] | 0.767 | No |
| sub-010/ses-01 | 0.384 [0.257-0.411] | 0.378 [0.300-0.367] | 0.376 [0.271-0.395] | 0.803 | No |
| sub-015/ses-01 | 0.409 [0.242-0.435] | 0.375 [0.290-0.389] | 0.274 [0.271-0.405] | 0.940 | Yes |
| sub-015/ses-02 | 0.269 [0.257-0.412] | 0.333 [0.304-0.356] | 0.309 [0.287-0.382] | 0.847 | No |
| sub-018/ses-01 | 0.411 [0.256-0.426] | 0.317 [0.286-0.381] | 0.313 [0.254-0.419] | 0.550 | No |

Only sub-015/ses-01 passes every session check. The group binary-control
mean is 0.753 (threshold 0.85); the baseline-category mean is 0.384, above
its group null interval of 0.299-0.371. The two group sequence controls pass
their null intervals, but only one of four participants has an eligible
session. Therefore the overall v2 gate fails. The full rerun outputs,
including exact fold scores and intervals, are in
[`docs/development_diagnostics.md`](docs/development_diagnostics.md) and
[`docs/development_diagnostics/development_diagnostics.json`](docs/development_diagnostics/development_diagnostics.json).

The corrected all-modality timeline found no previous-task overlap with
`[-0.5,0)`, although the tightest inferred quiet gap is about 0.23 seconds.
Pooled posterior ERPs peak in the expected 80-250 ms interval in all five
sessions. The weak sub-018 binary control is not explained by a detected
flat/noisy channel or gross event shift; interpolation history is not
available in the derivative metadata.

These findings leave the cause of pre-stimulus category predictability
unresolved. **The locked v2 H1/H2 searches and confirmatory analyses remain
stopped.** A separate v6 development-only time-resolved diagnostic was run
later; it is exploratory and does not override the failed v2 gate. No
imagination analysis or confirmatory EEG analysis was run. The default
runner saves and prints the v2 checks, then returns a nonzero status when the
gate fails. The optional
`--sanity-checks-reviewed-and-passed` acknowledgment cannot override a failed
gate. This is a stopped analysis round, not evidence that category decoding
is impossible.

## Development-only time-resolved follow-up (v6)

A separate exploratory analysis used only the same five fixed development
sessions. It measured label-free posterior ERP/GFP response timing and
time-resolved category decoding with five-sample (78 ms) windows. Four of
five sessions had a significant label-free posterior response cluster; the
participant-equal posterior ERP peaked at 328 ms, with a broad half-peak
range of 281-406 ms. The participant-bootstrap 95% interval for peak
latency was wide (109-563 ms).

No participant-level category cluster was significant for posterior or
all-channel data with either shrinkage LDA or logistic regression. The
category LOPO procedure selected no window. The label-free posterior LOPO
response-window overlap was 281-391 ms; it is a candidate response interval,
not evidence of an optimal category window. The posterior shrinkage-LDA
LOPO post-minus-pre difference was 0.025 (participant-bootstrap 95% CI
[-0.028, 0.085]), which includes zero.

The full findings, figures, caveats, and slide summary are in
[`docs/response_window_report.md`](docs/response_window_report.md). A
proposed v3 protocol is available in
[`docs/analysis_plan_draft_v3.md`](docs/analysis_plan_draft_v3.md), and the
advisor decision record is in [`docs/advisor_review.md`](docs/advisor_review.md).
The v3 document is a draft only: `analysis-plan-v2` remains the active guard,
confirmatory participants remain unopened, and no v3 tag has been created.

### How to read the figure

The default figure is `results/primary_dataset_demo.png`. It contains an EEG
trace for one selected trial, its true event class, the model's predicted
class, and a representative image associated with that predicted class. The
top of the figure also reports cross-validated accuracy, balanced accuracy,
chance level, and permutation p-value.

The shown example is an out-of-fold prediction: its contiguous recording
window was held out while its model fold was trained, with a five-trial gap
from training data. The image is merely a sample for the predicted category.
The event labels do not contain a unique stimulus ID, so the figure cannot
verify that the displayed picture is the exact one presented to the
participant.

The command also prints a JSON summary to the terminal with task, participant,
channel count, sampling rate, per-class counts and accuracies, fold/gap
details, permutation results, image paths, and split limitations. It does not
currently save a separate JSON report file.

## Dataset and evaluation details

The primary dataset is Wilson et al.'s **EEG-based BCI Dataset of Semantic
Concepts for Imagination and Perception Tasks**, OpenNeuro `ds004306`.

- Snapshot: v1.0.1; DOI: `10.18112/openneuro.ds004306.v1.0.1`
- Dataset description records a CC0 license.
- Categories: penguin, guitar, flower.
- Tasks include pictorial, written, and auditory perception/imagination; this
  demo uses pictorial perception or pictorial imagination only.
- The recording uses a 124-channel ANT Neuro gel cap at 1024 Hz.
- Sub-03 has 50 pictorial trials per class per task in the selected session.

The demo uses the authors' preprocessed split FIF derivative. The raw sub-03
EEGLAB `.set` references `sub3_sess3.fdt`, which is missing from the downloaded
snapshot; the demo does not use that raw file. The derivative has been cleaned
using the full montage, so results from pretending it is a lower-channel
device would be optimistic.

The current three-class cross-validation holds out contiguous, balanced
temporal windows with a five-trial gap. Scaling is fitted only on each fold's
training trials. The binary task control holds complete matched
perception/imagination pairs together in contiguous folds, also with a
five-pair gap. The BIDS event table has onset, duration, trial type, value,
and sample fields; pictorial trial labels do not provide a unique picture ID.
Thus neither analysis can guarantee that repeated pictures are isolated
between training and test. These are not session-held-out or
participant-held-out evaluations.

## Setup and run (Windows)

Run commands from the repository directory (the folder containing
`requirements.txt`). If the project virtual environment already exists, use
it; otherwise create one:

```powershell
Set-Location 'C:\path\to\Imagine_it\imagine_it'
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run the software tests:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The test suite uses small synthetic arrays and the mock adapter only as test
fixtures. It does not download ds004306 or treat test scores as scientific
results.

### Download data and create the demonstration

The required participant and preprocessed derivative files are large (the
preprocessed sub-03 derivative is about 2.4 GB). Check available disk space.
The following downloads one participant's BIDS files, the preprocessed EEG,
and original stimulus images into the Git-ignored `data/` directory:

```powershell
.\.venv\Scripts\python.exe -c "import openneuro; openneuro.download(dataset='ds004306', tag='1.0.1', target_dir=r'data\ds004306', include=['sub-03/**', 'derivatives/preprocessed/sub-03/ses-03/eeg/sub3_sess3_50_ica_eeg.fif', 'derivatives/preprocessed/sub-03/ses-03/eeg/sub3_sess3_50_ica_eeg-1.fif', 'stimuli/pictorial/highres/penguin/1.jpg', 'stimuli/pictorial/highres/guitar/17.JPEG', 'stimuli/pictorial/highres/flower/3.JPEG'])"
```

Run the imagination demo (no headset required):

```powershell
.\.venv\Scripts\python.exe -m imagen_it.visual_imagery.primary_dataset_demo --task imagination
```

The figure is written to `results/primary_dataset_demo.png`; the JSON
evaluation summary is printed to the terminal. For perception, run:

```powershell
.\.venv\Scripts\python.exe -m imagen_it.visual_imagery.primary_dataset_demo --task perception
```

The task-control command compares pictorial perception with imagination
using paired 3-second epochs, contiguous pair-block folds, and a five-pair
gap. It writes a JSON report:

```powershell
.\.venv\Scripts\python.exe -m imagen_it.visual_imagery.task_control --permutations 199
```

### Run the latest development-only results and view them

The v6 analysis answers two focused questions using the five fixed
development sessions only:

1. **When does EEG show a response after a seen picture?**
2. **Can these EEG signals reliably distinguish penguin, guitar, and flower?**

To reproduce the analysis from the repository folder, where `requirements.txt`
is located:

```powershell
Set-Location 'C:\Users\hz\Documents\GitHub\Imagine_it\imagine_it'
.\.venv\Scripts\python.exe -m imagen_it.visual_imagery.response_window_analysis --repository-root .
```

This uses local cached development epochs and preprocessed development EEG.
It regenerates figures and `response_window_results.json` in
`docs\response_window_figures\`, and prints a short JSON summary in the
terminal. It does not use a headset or access confirmatory participants.
If it reports a missing development file/cache, stop and check the dataset
setup; do not use an override or download confirmatory participants.

For the instructor-facing explanation, open the corrected deck
`docs\EEG_Instructor_Results_v6_revised.pptx`. For the complete results, figures,
methods, and limitations, open `docs\response_window_report.md`. The most
useful individual visuals are `response_group_posterior.png` (response
timing) and `categories_posterior_shrinkage_lda.png` (category decoding).

**Main result in one sentence:** the EEG shows a group response peaking near
328 ms, but this analysis did not find a reliable category-decoding window.
The results are exploratory development findings, not proof that decoding is
impossible and not an approved confirmatory test.

Reproduce the Stage 0 event audit and legacy-split shuffled-label diagnostic:

```powershell
.\.venv\Scripts\python.exe -m imagen_it.visual_imagery.stage0_diagnostics --permutations 199 --seed 7
```

Run the locked time-domain development sanity preflight (no H1 search):

```powershell
.\.venv\Scripts\python.exe -m imagen_it.visual_imagery.time_domain_analysis --repository-root .
```

This writes `results/time_domain/development_sanity_checks.json`. The optional
`--sanity-checks-reviewed-and-passed` flag is an explicit manual acknowledgment
required before the H1 search; it is not appropriate while the checks above
remain unresolved.

Useful options include:

```text
--dataset-root PATH     Dataset directory (default: data/ds004306)
--participant ID        Participant (default: sub-03)
--session ID            Session (default: ses-03)
--task imagination|perception
--permutations N        Group permutations (default: 199)
--seed N                Random seed (default: 7)
--example-index N       Trial to show in the figure (default: 0)
--output PATH           Figure path (default: results/primary_dataset_demo.png)
```

An optional metadata/event inspection command is:

```powershell
.\.venv\Scripts\python.exe -m imagen_it.visual_imagery.verify_ds004306
```

It summarizes available subject event metadata; it does not train or evaluate
a classifier.

## Repository map

| Location | Purpose |
|---|---|
| `imagen_it/visual_imagery/primary_dataset_demo.py` | Dataset-first epoching, blocked classifier evaluation, permutation test, figure, and console report |
| `imagen_it/visual_imagery/evaluation.py` | Balanced contiguous-block splits with train/test class balancing and temporal gaps |
| `imagen_it/visual_imagery/task_control.py` | Paired perception-versus-imagination positive control |
| `imagen_it/visual_imagery/stage0_diagnostics.py` | Dataset/event inventory and reproducible legacy-split null diagnostic |
| `imagen_it/visual_imagery/features.py` | Log band-power feature extraction |
| `imagen_it/visual_imagery/loader.py` | BIDS event helpers and explicit missing-EEGLAB-data errors |
| `imagen_it/visual_imagery/verify_ds004306.py` | Dataset metadata/event inspection |
| `imagen_it/visual_imagery/adapters.py` | Acquisition interface and synthetic test-only mock |
| `imagen_it/visual_imagery/devices.py` | YAML profile loading and channel-subset selection |
| `imagen_it/visual_imagery/preprocessing.py` | Prototype profile-driven resampling/filter/reference helpers |
| `imagen_it/visual_imagery/image_lookup.py` | Validate and retrieve a stored image for a closed-set class |
| `configs/` | Default class/dataset settings and virtual channel profiles |
| `tests/` | Unit tests, including synthetic fixtures that do not enter demo results |
| `docs/requirements.md` | Software and research-pipeline requirements |
| `docs/analysis_plan_locked_v2.md` | Active locked analysis plan; sanity gate failed and confirmatory work is paused |
| `docs/advisor_review.md` | Decisions requested from the advisor |
| `docs/data-inventory.md` | Verified ds004306 inventory and THINGS-EEG2 metadata blockers |
| `docs/decisions.md` | Advisor decision and analysis authorization boundary |
| `docs/results-log.md` | Gate record and bounded provenance/timing audit |
| `docs/reproducibility.md` | Environment and reproduction commands |
| `configs/participant_split.json` | Fixed participant-level development/confirmatory assignment |
| `CHANGELOG.md` | Work completed and known follow-up |

## What is implemented, and what is missing

### Implemented in the current prototype

- A real-data, no-headset run using the selected ds004306 preprocessed EEG,
  BIDS events, and original class images.
- Pictorial imagination/perception epoch extraction (4 s / 3 s), band-power
  features, fold-local scaling, logistic regression, balanced contiguous
  blocks with gaps, and block-preserving permutation tests.
- A paired perception-versus-imagination binary control, evaluated with
  contiguous paired blocks and a gap.
- A reproducible Stage 0 audit of event counts, timing, local files, the
  historical split, and its shuffled-label null.
- The locked v2 sanity preflight has been reproduced and failed. Confirmatory
  ds004306 perception, imagery, and transfer analyses remain paused. The
  separate v6 development-only time-resolved report is exploratory and does
  not override the failed gate.
- A figure and terminal JSON report that expose the prediction and evaluation
  results, including the near-chance category outcomes.
- Basic dataset/event inspection, profile configuration/channel selection,
  separate preprocessing/evaluation helpers, and test-only synthetic fixtures.

### Not implemented or not established

- Reliable above-chance category decoding: current three-class results are
  near chance and do not establish a category signal.
- Picture-ID-independent evaluation, because unique picture IDs are missing
  from the event labels used here.
- Cross-session or cross-participant generalization, confidence intervals, or
  evidence from additional participants.
- A fair benchmark against the dataset authors' results using the same task,
  split, and metrics.
- Evidence that the perception category positive control is above chance:
  current sub-03/ses-03 performance is 31.3% versus 33.3% chance.
- Live, labeled mental-imagery collection; experiment cues/timing; online
  prediction; confidence-based abstention; or an operator interface.
- A selected or supported physical EEG headset. The generic adapter interface
  and device profiles are scaffolding; the only implemented adapter is a
  synthetic test mock, and it is not used by the dataset demo.
- A saved/reloadable trained model or a full inference path for new recordings.
- Raw-data artifact rejection and signal-quality validation in the primary
  demo; it consumes the authors' preprocessed derivative.
- Validation of the virtual low-channel profiles on real devices. They are
  channel subsets of gel-cap data and do not simulate dry-electrode noise,
  amplifier differences, placement error, or device-specific preprocessing.
- Reconstruction or retrieval of the exact imagined image. The output is one
  representative stored image selected by predicted class.

The analysis and authorization status is summarized in
[`docs/decisions.md`](./docs/decisions.md). Documentation, software tests,
general pipeline engineering, and separately labeled THINGS-EEG2 development
may continue. No new confirmatory ds004306 perception, imagery, or transfer
analysis is authorized while the provenance/timing audit and protocol
decision remain unresolved. Do not modify or overwrite the failed v2 result.
Any ds004306 timing/filter sensitivity check must be explicitly labeled
exploratory and kept separate from the locked gate. The requirements document
defines software acceptance; it does not authorize scientific analyses.

## Limitations and responsible use

- The current result is from one participant and one session; it does not
  establish generalization to other people or sessions.
- Pictorial imagination follows perception of the same picture in the study,
  so residual perception-related information may remain in EEG.
- The group split is limited by absent stimulus IDs, and the preprocessed
  derivative has full-montage cleaning/interpolation.
- Imagery engagement cannot be verified from the signal alone.
- EEG is sensitive personal data. Keep it local, use participant codes, and
  follow applicable consent, ethics, and institutional data-handling rules
  before collecting or analyzing research-participant data.
- This software is a research prototype, not a clinical or diagnostic tool.

## References

- Wilson et al. (2023), [EEG-based BCI Dataset of Semantic Concepts for
  Imagination and Perception Tasks](https://doi.org/10.1038/s41597-023-02287-9).
- [OpenNeuro ds004306 v1.0.1](https://doi.org/10.18112/openneuro.ds004306.v1.0.1).
- Huang et al. (2024), [A Spatio-Temporal Capsule Neural Network with
  Self-Correlation Routing for EEG Decoding of Semantic Concepts of
  Imagination and Perception Tasks](https://doi.org/10.3390/s24185988). Its
  reported task is perception-versus-imagination classification, not the
  three-way category decoding evaluated here.
