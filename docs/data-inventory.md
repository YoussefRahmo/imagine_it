# VISTA-EEG Data Inventory

**Status:** Verified facts are separated from unknowns. No confirmatory
ds004306 data were accessed for this inventory.
**Local audit date:** 2026-12-31.

## Dataset roles and verification status

| Dataset | Planned role | Current repository status |
|---|---|---|
| OpenNeuro ds004306, v1.0.1 | Three-category within-dataset perception/imagery development and, only after authorization, source-to-target perception transfer | Development event tables, author-preprocessed FIF derivatives, and time-domain caches exist for five fixed sessions. Confirmatory EEG remains unopened. |
| THINGS-EEG2 | Main viewed-image dataset for held-out-image/concept work and future source data for cross-dataset perception transfer | No dataset files, event maps, split manifests, or loader integration were found in the inspected repository. Metadata and access must be audited before use. |
| Alljoined-1.6M / NEMAR nm000134 | Not a core dataset; only consider later for a distinct hardware/domain-transfer question | Not inventoried or approved. License and overlap risks require review before any use. |
| EEG-ImageNet, Gao et al., and other datasets | Not planned as a third core dataset | Not inventoried or approved. Do not add without a distinct, predeclared research gap. |

THINGS-EEG2-only engineering may proceed separately with a fixed,
leakage-resistant split after its official release, license, labels,
stimulus identities, and split structure are verified. Such a run is not
cross-dataset transfer. Do not use ds004306 outcomes to tune it.

## OpenNeuro ds004306

### Source and license

- Dataset: *EEG Semantic Imagination and Perception Dataset*.
- OpenNeuro snapshot: `ds004306`, version `1.0.1`.
- DOI: [10.18112/openneuro.ds004306.v1.0.1](https://doi.org/10.18112/openneuro.ds004306.v1.0.1).
- Local `dataset_description.json` records `License: CC0`.
- Dataset paper: Wilson et al. (2023), [Scientific Data article](https://doi.org/10.1038/s41597-023-02287-9).
- The inventory's participant/session remote file counts and sizes were
  checked against OpenNeuro snapshot metadata on 2026-12-27. Current local
  development files were checked on 2026-12-31.

### Participant and session accounting

The local `participants.tsv` has 12 IDs. The dataset README says 13
participants; the OpenNeuro v1.0.1 tree contains 12 participant folders and
15 event sessions, consistent with the paper's 12 participants and 15
sessions. The README discrepancy remains unresolved. IDs `sub-10` through
`sub-19` in `participants.tsv` correspond to zero-padded folders
`sub-010` through `sub-019`.

| `participants.tsv` ID | BIDS folder | Event/FIF sessions | FIF segments |
|---|---|---|---:|
| sub-03 | sub-03 | ses-03 | 2 |
| sub-08 | sub-08 | ses-03 | 2 |
| sub-10 | sub-010 | ses-01 | 2 |
| sub-11 | sub-011 | ses-01 | 1 |
| sub-12 | sub-012 | ses-01, ses-02 | 4 |
| sub-13 | sub-013 | ses-01 | 2 |
| sub-14 | sub-014 | ses-01, ses-02 | 4 |
| sub-15 | sub-015 | ses-01, ses-02 | 3 |
| sub-16 | sub-016 | ses-01 | 2 |
| sub-17 | sub-017 | ses-01 | 2 |
| sub-18 | sub-018 | ses-01 | 1 |
| sub-19 | sub-019 | ses-01 | 1 |

The fixed participant split is
[`participant_split.json`](../configs/participant_split.json):

- Development: sub-03, sub-010, sub-015, sub-018.
- Confirmatory: sub-08, sub-011, sub-012, sub-013, sub-014, sub-016,
  sub-017, sub-019.

Sub-03 was used for pilot analysis and sub-015 event tables were previously
inspected; both stay development-only. The current local working set contains
the development events, their preprocessed FIF derivatives, and cached
epochs for five sessions: sub-03/ses-03, sub-010/ses-01, sub-015/ses-01,
sub-015/ses-02, and sub-018/ses-01. No confirmatory EEG or cache has been
opened. Downloaded data and caches are local and Git-ignored.

### Repository data layout

- BIDS events and sidecars:
  `data/ds004306/<BIDS-folder>/<session>/eeg/*_events.tsv` and
  `*_eeg.json`.
- Author-preprocessed derivatives:
  `data/ds004306/derivatives/preprocessed/<BIDS-folder>/<session>/eeg/*_50_ica_eeg*.fif`.
- Development time-domain caches:
  `data/cache/ds004306/time_domain_v1/<participant>_<session>.npz` with a
  companion `.json` provenance file.
- Class demonstration images:
  `data/ds004306/stimuli/pictorial/highres/<category>/`.
- Saved diagnostics/reports:
  `docs/development_diagnostics/`,
  `docs/response_window_figures/`, and `results/`.

The current time-domain workflow consumes the preprocessed FIF derivative;
raw EEGLAB `.set` files are not inputs to it. Some raw `.set` files refer to
missing `.fdt` companions and cannot be treated as complete raw recordings.

### Task labels and event mapping

The experiment includes pictorial, orthographic/text, and auditory
perception/imagination conditions. The current three-category pictorial
analysis uses flower, guitar, and penguin. Event tables contain `onset`,
`duration`, `trial_type`, `value`, and `sample`; the inspected event
`duration` values are zero. Pictorial category and complexity are parsed from
the event label, for example
`Perception_image_penguin_s`. Do not treat numeric `value` as a
dataset-wide category code: the mapping is session-dependent.

Verified pictorial-perception value mapping in the five development sessions:

| Session(s) | Flower c/m/s | Guitar c/m/s | Penguin c/m/s |
|---|---|---|---|
| sub-03/ses-03, sub-010/ses-01, sub-015/ses-02 | 101/102/103 | 104/105/106 | 107/108/109 |
| sub-015/ses-01 | 98/99/100 | 101/102/103 | 104/105/106 |
| sub-018/ses-01 | 89/90/91 | 92/93/94 | 95/96/97 |

The meanings of the `c`, `m`, and `s` complexity suffixes should be taken
from the dataset documentation; they are retained as labels but are not
needed to map the three semantic categories.

### Signal and preprocessing metadata

- BIDS EEG sidecars report 1024 Hz, 124 EEG channels, and
  `SoftwareFilters: n/a`.
- The inspected preprocessed FIF headers for the five development sessions
  report 1024 Hz, 124 EEG channels, high-pass metadata of 1 Hz and low-pass
  metadata of 512 Hz. This header does not establish the full historical
  derivative preprocessing or interpolation provenance.
- The current cache builder applies a 30 Hz low-pass to continuous data when
  the FIF header reports a higher low-pass, resamples the continuous data to
  64 Hz, then epochs around event markers. In the inspected MNE 1.13.2
  environment the filter default is zero-phase; backward temporal smearing
  is a plausible concern, not an established cause of the gate result.
- Development caches contain 124 channels and 225 samples per perception
  trial from -0.5 s to +3.0 s at 64 Hz. The 39-channel posterior subset is
  derived from the montage using the rule in the locked v2 plan.
- The event `sample` values exactly match rounded `onset * 1024 Hz` for all
  selected development pictorial-perception events. Matching FIF annotations
  were found for all selected events, within annotation-time conversion
  precision.
- These checks establish alignment to the dataset event marker, not exact
  physical display onset. No photodiode measurement or fixed
  trigger-to-display latency was found in the inspected local metadata.

### Development trial counts

Counts below are flower/guitar/penguin pictorial-perception trials.

| Participant/session | Trial counts | Cached perception shape |
|---|---|---|
| sub-03/ses-03 | 50/50/50 | 150 x 124 x 225 |
| sub-010/ses-01 | 50/50/50 | 150 x 124 x 225 |
| sub-015/ses-01 | 35/39/35 | 109 x 124 x 225 |
| sub-015/ses-02 | 50/50/50 | 150 x 124 x 225 |
| sub-018/ses-01 | 34/29/27 | 90 x 124 x 225 |

The v2 sanity gate failed. The session/group scores, block composition,
permutation definition, and remaining timing/filter uncertainty are recorded
in [`results-log.md`](./results-log.md). Keep confirmatory ds004306
perception, imagery, and transfer analyses paused under
[`decisions.md`](./decisions.md).

### Data and evaluation limitations

- Event tables do not include a unique picture/image identity. Repeated-image
  grouping and picture-held-out claims cannot be verified from these event
  tables alone.
- Perception event markers do not establish physical display onset; display
  latency is not measured in the inspected local metadata.
- The derivative is already preprocessed and the full historical filter and
  interpolation provenance is incomplete.
- No confirmatory participant EEG has been opened. Do not infer confirmatory
  label, signal, or quality properties from the remote inventory alone.
- Do not alter or overwrite the locked v2 result. Any approved sensitivity
  analysis must be predeclared, versioned, and labeled exploratory or as a
  separate protocol.

## THINGS-EEG2

**Planned role:** main viewed-image dataset for held-out-image/concept
evaluation and the source side of a future perception-transfer experiment.
The actual local data and official release metadata have not yet been
verified in this repository.

Before training or evaluation, record from the chosen official source:

- exact release/version, official URL/DOI, license, access conditions, and
  citation;
- participant, session, trial, and image counts;
- event codes, category mapping, image/exemplar identity, trial timing,
  channel layout/order, units, sampling rate, and preprocessing history;
- official train/test membership and whether repeated image identities or
  concepts cross those partitions;
- any target category mapping shared with ds004306 and its independent
  justification.

Keep repetitions of the same image together for image-generalization claims.
Use official test data only for final evaluation, not model selection.
Separate shared-category classification from retrieval among held-out image
identities. Until this metadata audit is complete, the acceptance criteria
cover pipeline scaffolding and synthetic tests only; no THINGS-EEG2 result or
cross-dataset-transfer claim is established.

## Other datasets and pretrained resources

- Alljoined-1.6M / NEMAR nm000134 is not a core dataset. Do not use it without
  a distinct predeclared domain/hardware question and current license and
  data-overlap review.
- EEG-ImageNet, Gao et al., and other datasets are not added unless a distinct
  research gap is documented and approved.
- EEG_Image_decode checkpoints/features are reference or reproduction
  resources until their training-data exposure, target overlap, input
  requirements, weights, code, and license are audited.
- BrainOmni, Brain-OF, Universal Brain, LaBraM, and other large EEG
  foundation models are deferred until the core pipeline is complete and a
  concrete unbiased evaluation is justified.
