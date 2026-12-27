# Imagine_it: Primary-Dataset EEG-to-Image Demo

Imagine_it is a research prototype for closed-set visual-imagery EEG
classification. The immediate goal is a no-headset demonstration using real
EEG from the primary public dataset: predict one known class, then show a
representative stored dataset image for that class.

This project is **not** image reconstruction or unrestricted thought reading.
A result only means that the tested EEG patterns were associated with the
prompted classes under the reported evaluation split.

## Current status

The repository includes:

- a common MNE `Raw`-style adapter interface;
- a hardware-free mock acquisition adapter;
- YAML device profiles for 4, 5, 8, 14, 19, 32, and 124-channel setups;
- profile-driven resampling, filtering, notch filtering, and reference handling;
- synthetic band-power feature extraction;
- leave-one-group-out evaluation scaffolding;
- closed-set predicted-class-to-stored-image lookup;
- ds004306 event and subject verification tools;
- an end-to-end primary-dataset demo that loads preprocessed EEG, runs
  grouped out-of-fold predictions, and creates an EEG-plus-image figure.

The demo is exploratory and does not establish generalization. The dataset's
BIDS event labels identify class and complexity, but not unique picture IDs;
therefore the current group split cannot guarantee that repeated pictures are
kept in one fold. Cross-participant/session evaluation, model comparison, and
time-resolved analysis remain future work.

The semantic 3-class task here is different from simply distinguishing
imagination from perception. It is a baseline for mapping EEG to the dataset's
object categories, not evidence that this project outperforms the dataset
authors' results; a fair comparison requires matching their split and metrics.

The requirements draft is in
[docs/requirements.md](docs/requirements.md). It is awaiting advisor review.
All completed and known-incomplete changes are tracked in
[CHANGELOG.md](CHANGELOG.md).

## Project goal

The target pipeline will support classifiers across hardware by changing a
device profile rather than the analysis code:

1. connect or load EEG through an acquisition adapter;
2. validate channels, units, sampling rate, and metadata;
3. attach a montage and standardize to MNE `Raw`/`Epochs`;
4. resample, filter, reference, and artifact-check the signal;
5. train and evaluate channel-flexible or device-specific models;
6. predict one of the configured closed-set classes;
7. display one of that class's stored images.

## Primary research dataset

The primary intended dataset is Wilson et al.'s
**EEG-based BCI Dataset of Semantic Concepts for Imagination and Perception
Tasks**, OpenNeuro `ds004306`.

- Dataset DOI: `10.18112/openneuro.ds004306.v1.0.1`
- License recorded in the dataset: `CC0`
- Classes: penguin, guitar, flower
- Tasks: imagination and perception across pictorial, written, and auditory stimuli
- Hardware: 124-channel ANT Neuro gel cap, 1024 Hz
- Verified sub-03: 124 EEG channels and 1024 Hz
- Real event names include `Perception_image_flower_c` and
  `Imagination_image_flower_c`

Sub-03 event timing confirms pictorial perception is followed about 3.45 to
3.50 seconds later by the matching imagination event in the sampled pairs.
Sub-03 has 50 pictorial trials per class for each task in this session. The
event labels provide class and complexity (not a unique picture ID), so the
demo groups by class and complexity and explicitly reports that limitation.

### Dataset file notes

The raw sub-03 `.set` references `sub3_sess3.fdt`, which is absent from the
snapshot. The snapshot does include the authors' preprocessed split `.fif`
derivative, which the demonstration uses. That derivative has been cleaned
using the full montage; results from channel subsets are therefore optimistic.

Keep downloaded data under `data/`. The repository ignores `data/`, and raw
participant data must not be committed.

## Virtual device profiles

The YAML profiles are in
[configs/device_profiles.yaml](configs/device_profiles.yaml). They define
simulated subsets for:

| Profile | Channels |
|---|---:|
| Four-channel subset | 4 |
| Five-channel subset | 5 |
| Occipital 8 | 8 |
| 14-channel Emotiv-style subset | 14 |
| 19-channel 10-20 cap | 19 |
| 32-channel cap | 32 |
| Full ds004306 montage | 124 |

These are simulated subsets of the gel-based research dataset. They do not
model real dry-electrode noise, amplifier differences, or placement variation,
so their performance is an optimistic upper-bound experiment, not evidence
that a consumer headset will perform similarly.

Profile settings are loaded through
[imagen_it/visual_imagery/devices.py](imagen_it/visual_imagery/devices.py).
Nearest montage substitutions are reported rather than silently hidden.

## Signal-to-image demo

No headset or hardware acquisition is needed to run the primary-dataset demo.

## Setup

Use the existing Windows virtual environment:

```powershell
Set-Location 'C:\Users\hz\Documents\GitHub\Imagine_it\imagine_it'
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run the test suite:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Run the Stage-0 ds004306 subject summary:

```powershell
.\.venv\Scripts\python.exe -m imagen_it.visual_imagery.verify_ds004306
```

### Download one participant and run the demo

The preprocessed sub-03 FIF derivative is about 2.4 GB total. Check free disk
space before downloading. This fetches one participant's BIDS files, the
preprocessed EEG, and one representative image per class:

```powershell
.\.venv\Scripts\python.exe -c "import openneuro; openneuro.download(dataset='ds004306', tag='1.0.1', target_dir=r'data\ds004306', include=['sub-03/**', 'derivatives/preprocessed/sub-03/ses-03/eeg/sub3_sess3_50_ica_eeg.fif', 'derivatives/preprocessed/sub-03/ses-03/eeg/sub3_sess3_50_ica_eeg-1.fif', 'stimuli/pictorial/highres/penguin/1.jpg', 'stimuli/pictorial/highres/guitar/17.JPEG', 'stimuli/pictorial/highres/flower/3.JPEG'])"
```

Then classify the pictorial-imagination EEG and create the demo figure:

```powershell
.\.venv\Scripts\python.exe -m imagen_it.visual_imagery.primary_dataset_demo --task imagination
```

The result is saved to `results\primary_dataset_demo.png`. The figure shows
one held-out EEG trial, its true and predicted classes, and a representative
image selected by the predicted class. The command reports per-class trial
counts, chance level, accuracy, per-class accuracy, and a group-level
permutation p-value. The permutation shuffles class labels among the grouped
fold units within complexity levels. Use `--task perception` for a separate
perception demo.

This is a single-participant/session exploration, not a cross-participant
result. The selected image represents the predicted **class**; it is not
claimed to be the exact picture shown in that trial because unique stimulus
IDs are absent from the BIDS event labels.

### First real-data result

For the current `sub-03` / `ses-03` pictorial-imagination run:

- 50 trials per class (penguin, guitar, flower); 150 total.
- Nine-fold group CV, holding out one class-by-complexity group at a time.
- Accuracy and balanced accuracy: **22.7%**; 3-class chance: **33.3%**.
- Group-level permutation test (199 permutations, within complexity):
  **p = 0.815**.
- Per-class accuracy: flower 28%, guitar 24%, penguin 16%.

This is below chance and does not show reliable semantic-class decoding.
It is useful as an honest pipeline/feasibility demonstration, not as evidence
of an improved scientific result. The exact picture IDs are missing from these
event labels, and this single-session estimate has no confidence interval yet.

## Evaluation rules

Every future accuracy report must include:

- chance level;
- trial counts per class;
- exact participant/session/block/picture split;
- whether the label is perception or imagination;
- per-participant spread;
- per-class results;
- per-complexity results;
- a confidence interval or uncertainty estimate;
- a chance-level permutation or binomial comparison.

Use group-wise cross-validation. Never randomly split trials that belong to
the same block or session, and keep repeated versions of a picture in one
fold. Fit scaling, feature selection, CSP, and interpolation only within each
training fold.

Seen-image datasets such as THINGS-EEG2 or EEG-ImageNet may support channel-
count experiments, but must not be presented as evidence that visual imagery
can be decoded.

## Known limitations

- The primary dataset has only a small number of trials per class and session.
- Participants may differ substantially in imagery ability.
- Engagement during imagination cannot be verified.
- Pictorial imagination follows perception of the same picture, creating a
  possible leftover-perception signal.
- The dataset uses a 124-channel five-percent montage and a gel cap.
- Frontal and temporal consumer channels may miss posterior visual-cortex
  activity.
- The public dataset license and snapshots must be checked before redistribution.
- No cross-participant imagery performance has been established.

## References

- Wilson et al. (2023), [EEG-based BCI Dataset of Semantic Concepts for
  Imagination and Perception Tasks](https://doi.org/10.1038/s41597-023-02287-9).
- OpenNeuro dataset [ds004306 v1.0.1](https://doi.org/10.18112/openneuro.ds004306.v1.0.1),
  CC0.

## Privacy and research use

EEG can be personally sensitive. Store participant data locally, use
participant codes, and obtain applicable consent and ethics approval before
collecting or analyzing research-participant data. The software does not
provide ethics approval or scientific evidence that a proposed protocol works.
