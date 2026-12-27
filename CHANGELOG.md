# Changelog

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
- Corrected the initial subject check to use sub-03: this snapshot has 13 participant directories/records in the README/participants metadata, not 12.
- Added a no-headset primary-dataset demo plan after confirming sub-03's preprocessed FIF derivatives and representative original stimulus images are listed in OpenNeuro.
- Updated the README and requirements draft to prioritize public EEG loading and class-to-image demonstration over Muse 2 acquisition.
- Implemented the primary-dataset demo: four-second pictorial task epochs, band-power features, scaled logistic regression, held-out class-by-complexity group folds, group-level permutation test, and an EEG/prediction/stimulus figure.
- The demo's figure uses the predicted class to show a representative original dataset image; it does not claim the exact stimulus identity.
- Ran the actual sub-03 imagery demo: 150 trials (50/class), 22.7% grouped out-of-fold accuracy and balanced accuracy versus 33.3% chance, permutation p=0.815 (199 permutations). This does not demonstrate above-chance class decoding.
- Rewrote the README as a complete project and demo guide, including exact setup/run steps, signal-to-image pipeline, score interpretation, data provenance, synthetic-test-only scope, implemented functionality, and limitations/missing work.
- Clarified that only the public ds004306 EEG/events/stimulus images enter the demonstration and reported metrics; synthetic signals remain confined to the mock adapter and unit-test fixtures.
- Removed the unused Muse 2-specific acquisition, capture command, tests, and BrainFlow dependency because no headset has been selected. The generic adapter interface and test-only mock remain.

### Needs advisor review

- `docs/requirements.md` was adjusted to specify the primary-dataset demo; advisor review remains needed for protocol and feasibility claims.
