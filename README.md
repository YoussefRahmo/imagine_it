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
3. Use each event onset to extract a four-second EEG epoch. The demo resamples
   these epochs to 256 Hz.
4. Calculate log power in four frequency bands (delta 1-4 Hz, theta 4-8 Hz,
   alpha 8-13 Hz, beta 13-30 Hz) for each channel.
5. Fit a standard scaler and regularized logistic-regression classifier
   inside grouped cross-validation folds, then create one out-of-fold
   prediction per trial.
6. Compare balanced accuracy with a group-level label-permutation test.
7. Select a representative original dataset image for the predicted class and
   plot it next to the held-out EEG example. This is a **class-level lookup**,
   not recovery of the particular picture seen or imagined.

The EEG supplied to this workflow is already an author-preprocessed
derivative. The demo does not run a new raw-signal artifact-removal pipeline.
The separate device-profile preprocessing utilities are prototype scaffolding
and are not used to produce the primary-demo metrics.

## Current real-data result

The documented run uses `sub-03`, `ses-03`, pictorial imagination, and the
ds004306 v1.0.1 snapshot:

| Measure | Result |
|---|---:|
| Trials | 150 total; 50 per class |
| Groups/folds | 9 class-by-complexity groups |
| Accuracy | 22.7% |
| Balanced accuracy | 22.7% |
| Three-class chance level | 33.3% |
| Group-permutation test | p = 0.815 (199 permutations) |
| Per-class accuracy | flower 28%; guitar 24%; penguin 16% |

Accuracy is the proportion of correct trial predictions. Balanced accuracy is
the mean of the per-class recall values; because the three classes have equal
trial counts in this run, it matches accuracy. Chance level is `1 / 3` for
three classes. The permutation p-value estimates how often the observed
balanced accuracy is matched or exceeded when group class assignments are
shuffled within complexity strata; it is not the probability that the model
is correct.

This score is **below chance**, and the permutation result provides no
evidence of reliable semantic-class decoding. It demonstrates that the
software can process real data and produce an honestly evaluated prediction
and figure; it is not a successful decoding result or an improvement over the
dataset authors' work. The estimate is from one participant/session and has
no confidence interval.

### How to read the figure

The default figure is `results/primary_dataset_demo.png`. It contains an EEG
trace for one selected trial, its true event class, the model's predicted
class, and a representative image associated with that predicted class. The
top of the figure also reports cross-validated accuracy, balanced accuracy,
chance level, and permutation p-value.

The shown example is an out-of-fold prediction: its class-by-complexity group
was held out while its model fold was trained. The image is merely a sample
for the predicted category. The event labels do not contain a unique stimulus
ID, so the figure cannot verify that the displayed picture is the exact one
presented to the participant.

The command also prints a JSON summary to the terminal with task, participant,
channel count, sampling rate, per-class counts and accuracies,
class-by-complexity group accuracies, permutation details, image paths, and a
warning about the split limitations. It does not currently save a separate
JSON report file.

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

Cross-validation holds out each of the nine class-by-complexity groups in
turn. Scaling is fitted only on each fold's training trials. The permutation
test shuffles labels among groups within complexity. However, BIDS events
provide class and complexity but no unique picture IDs; consequently, this
split cannot guarantee that repeated pictures are isolated between training
and test. It is not a picture-held-out, session-held-out, or
participant-held-out evaluation.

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
| `imagen_it/visual_imagery/primary_dataset_demo.py` | Dataset-first epoching, grouped classifier, permutation test, figure, and console report |
| `imagen_it/visual_imagery/features.py` | Log band-power feature extraction |
| `imagen_it/visual_imagery/loader.py` | BIDS event helpers and explicit missing-EEGLAB-data errors |
| `imagen_it/visual_imagery/verify_ds004306.py` | Dataset metadata/event inspection |
| `imagen_it/visual_imagery/adapters.py` | Acquisition interface and synthetic test-only mock |
| `imagen_it/visual_imagery/devices.py` | YAML profile loading and channel-subset selection |
| `imagen_it/visual_imagery/preprocessing.py` | Prototype profile-driven resampling/filter/reference helpers |
| `imagen_it/visual_imagery/evaluation.py` | Generic leave-one-group-out evaluation helper |
| `imagen_it/visual_imagery/image_lookup.py` | Validate and retrieve a stored image for a closed-set class |
| `configs/` | Default class/dataset settings and virtual channel profiles |
| `tests/` | Unit tests, including synthetic fixtures that do not enter demo results |
| `docs/requirements.md` | Requirements draft awaiting advisor review |
| `CHANGELOG.md` | Work completed and known follow-up |

## What is implemented, and what is missing

### Implemented in the current prototype

- A real-data, no-headset run using the selected ds004306 preprocessed EEG,
  BIDS events, and original class images.
- Pictorial imagination or perception epoch extraction, band-power features,
  fold-local scaling, logistic regression, grouped out-of-fold predictions,
  and a group-level permutation test.
- A figure and terminal JSON report that expose the prediction and evaluation
  results, including the below-chance outcome.
- Basic dataset/event inspection, profile configuration/channel selection,
  separate preprocessing/evaluation helpers, and test-only synthetic fixtures.

### Not implemented or not established

- Reliable above-chance decoding: the current real-data score is below chance.
- Picture-ID-independent evaluation, because unique picture IDs are missing
  from the event labels used here.
- Cross-session or cross-participant generalization, confidence intervals, or
  evidence from additional participants.
- A fair benchmark against the dataset authors' results using the same task,
  split, and metrics.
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

The project requirements are a draft, not an approved research protocol.
Before making scientific or product claims, the advisor/research team still
needs to agree on the task, participant/session split, sample size, and
success criteria.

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
