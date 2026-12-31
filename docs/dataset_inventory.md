# ds004306 Participant and Derivative Inventory

> Historical inventory filename retained for existing references. The
> maintained dataset inventory, including verified development data and
> THINGS-EEG2 verification blockers, is now
> [`data-inventory.md`](./data-inventory.md).

Inventory checked against OpenNeuro v1.0.1 on 2026-12-27. Remote paths and
file sizes were read from the OpenNeuro snapshot metadata; participant EEG
contents for the confirmatory set were not downloaded or opened.

## Participant-count reconciliation

- Local `participants.tsv`: 12 IDs: `sub-03`, `sub-08`, `sub-10`,
  `sub-11`, `sub-12`, `sub-13`, `sub-14`, `sub-15`, `sub-16`, `sub-17`,
  `sub-18`, and `sub-19`.
- Dataset `README`: says 13 participants (10 with one session and 3 with two,
  implying 16 sessions).
- OpenNeuro v1.0.1 file tree: 12 participant folders and 15 event sessions.
- Wilson et al. (2023): reports 12 participants and 15 sessions (9 people
  with one session and 3 returning for a second session).

The file tree agrees with `participants.tsv` and the paper, not the dataset
README count. IDs `sub-10` through `sub-19` are zero-padded to `sub-010`
through `sub-019` in BIDS file paths. This is a naming-format difference,
not an extra or missing participant.

## Remote event and derivative coverage

Every listed event session has a preprocessed FIF derivative in the OpenNeuro
tree. Some continuous recordings are split into multiple linked FIF files;
the segment count below is not the session count.

| `participants.tsv` ID | OpenNeuro folder | Event sessions | FIF sessions | FIF segments | Raw bytes | FIF bytes |
|---|---|---|---|---:|---:|---:|
| `sub-03` | `sub-03` | `ses-03` | `ses-03` | 2 | 39,851,681 | 2,445,612,739 |
| `sub-08` | `sub-08` | `ses-03` | `ses-03` | 2 | 38,142,103 | 2,339,633,469 |
| `sub-10` | `sub-010` | `ses-01` | `ses-01` | 2 | 40,079,902 | 2,459,793,743 |
| `sub-11` | `sub-011` | `ses-01` | `ses-01` | 1 | 30,985,091 | 1,898,906,210 |
| `sub-12` | `sub-012` | `ses-01`, `ses-02` | `ses-01`, `ses-02` | 4 | 75,917,034 | 4,656,425,758 |
| `sub-13` | `sub-013` | `ses-01` | `ses-01` | 2 | 38,616,546 | 2,369,048,175 |
| `sub-14` | `sub-014` | `ses-01`, `ses-02` | `ses-01`, `ses-02` | 4 | 78,249,328 | 4,801,489,716 |
| `sub-15` | `sub-015` | `ses-01`, `ses-02` | `ses-01`, `ses-02` | 3 | 69,599,490 | 4,270,143,339 |
| `sub-16` | `sub-016` | `ses-01` | `ses-01` | 2 | 35,131,645 | 2,152,939,303 |
| `sub-17` | `sub-017` | `ses-01` | `ses-01` | 2 | 37,824,217 | 2,319,902,135 |
| `sub-18` | `sub-018` | `ses-01` | `ses-01` | 1 | 29,605,122 | 1,817,972,341 |
| `sub-19` | `sub-019` | `ses-01` | `ses-01` | 1 | 28,024,760 | 1,718,070,319 |

Remote raw files plus preprocessed FIF files total 33,791,964,166 bytes
(about 33.8 GB decimal). The C: drive had 144,222,179,328 bytes free at the
time of the check. Download only the development participants first and
download one participant at a time. Do not delete source data to reclaim
space.

## Local files and development boundary

At the time of the initial inventory, local event files existed for
`sub-03/ses-03`, `sub-015/ses-01`, and `sub-015/ses-02`, and only
`sub-03/ses-03` had local preprocessed FIF files. The subsequent
development-only download added `sub-010/ses-01` and `sub-018/ses-01` and
their preprocessed FIF files. Development caches have now been built for all
five fixed development sessions. Event sample/onset alignment and
BIDS-to-FIF annotation labels/onsets were checked for those sessions. No
confirmatory EEG or caches have been accessed. Raw EEGLAB `.set` files are
not used by the time-domain pipeline; some have no matching `.fdt`
companion.

The fixed split is stored in `configs/participant_split.json`:

- Development: `sub-03`, `sub-010`, `sub-015`, `sub-018`.
- Confirmatory: `sub-08`, `sub-011`, `sub-012`, `sub-013`, `sub-014`,
  `sub-016`, `sub-017`, `sub-019`.

`sub-03` was previously used for pilot scores and `sub-015` event tables
were previously inspected; both are intentionally development-only. At this
inventory checkpoint, no confirmatory EEG files have been downloaded or
loaded.
