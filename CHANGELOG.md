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

### Needs advisor review

- `docs/requirements.md` has not yet been comprehensively rewritten for the new dataset and device-agnostic scope.
- The README now describes the implemented device-agnostic foundation and remaining work; advisor review is still needed for protocol and feasibility claims.
