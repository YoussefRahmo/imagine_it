# Imagine_it: Device-Agnostic Visual-Imagery EEG Prototype

Imagine_it is a research software prototype for closed-set visual mental
imagery. A participant imagines one known item, EEG is classified into a
configured class, and the system selects a stored image for that class.

This project is **not** image reconstruction or unrestricted thought reading.
A result only means that the tested EEG patterns were associated with the
prompted classes under the reported evaluation split.

## Current status

The repository has begun a device-agnostic rewrite. The implemented foundation
includes:

- a common MNE `Raw`-style adapter interface;
- a Muse 2 BrainFlow capture adapter;
- a hardware-free mock acquisition adapter;
- YAML device profiles for 4, 5, 8, 14, 19, 32, and 124-channel setups;
- profile-driven resampling, filtering, notch filtering, and reference handling;
- synthetic band-power feature extraction;
- leave-one-group-out evaluation scaffolding;
- closed-set predicted-class-to-stored-image lookup;
- ds004306 event and subject verification tools.

The full EEG decoding experiment is not implemented yet. In particular,
dataset epoch extraction, leakage-safe picture-level folds, model comparison,
time-resolved analysis, and complete report generation remain future work.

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
Repeated picture IDs and block/session structure make picture/group-aware
cross-validation essential.

### Dataset snapshot limitation

Only metadata and sub-03 event/channel files were downloaded during verification.
The sub-03 `.set` references `sub3_sess3.fdt`, but that external binary was not
available in the downloaded snapshot. The loader therefore reports a clear
missing-data error instead of silently fabricating or altering the signal.

Keep downloaded data under `data/`. The repository ignores `data/`, and raw
participant data must not be committed.

## Virtual device profiles

The YAML profiles are in
[configs/device_profiles.yaml](configs/device_profiles.yaml). They define
simulated subsets for:

| Profile | Channels |
|---|---:|
| Muse 4 | 4 |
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

## Acquisition

The Muse 2 adapter at
[imagen_it/visual_imagery/muse2.py](imagen_it/visual_imagery/muse2.py) remains
available for short raw-signal tests. It is only one adapter and does not
represent the core analysis pipeline.

The project also provides interfaces for:

- public-dataset file loaders;
- BrainFlow boards;
- LSL streams;
- hardware-free mock acquisition.

No hardware is required for unit tests.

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

Run the Muse 2 raw capture utility:

```powershell
.\.venv\Scripts\python.exe -m imagen_it.visual_imagery.capture --help
.\.venv\Scripts\python.exe -m imagen_it.visual_imagery.capture --output data\muse2_check.npz --seconds 10
```

The Muse 2 utility records unlabeled data. It cannot train or validate an
imagery classifier.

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
- No public dataset in this repository demonstrates Muse 2 imagery decoding.

## Privacy and research use

EEG can be personally sensitive. Store participant data locally, use
participant codes, and obtain applicable consent and ethics approval before
collecting or analyzing research-participant data. The software does not
provide ethics approval or scientific evidence that a proposed protocol works.
