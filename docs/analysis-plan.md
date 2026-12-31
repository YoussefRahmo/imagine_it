# VISTA-EEG Analysis Plan

## Status

This is a project-wide index. The active confirmatory guard is
[`analysis_plan_locked_v2.md`](./analysis_plan_locked_v2.md), tagged
`analysis-plan-v2`. `analysis_plan_draft_v3.md` is exploratory and must not
authorize confirmatory access.

## Primary research question

Can EEG models trained on viewed-image EEG decode semantic categories for
held-out images or transfer to perceived-image EEG from a second dataset?

## Exploratory research question

Can models decode the content of imagined images, and does perception
training improve that decoding?

## Current evidence boundary

- Development-only ds004306 findings are reported in
  [`development_diagnostics.md`](./development_diagnostics.md).
- The exploratory v6 time-resolved report is in
  [`response_window_report.md`](./response_window_report.md).
- The locked v2 development sanity gate currently fails.
- No new confirmatory ds004306 perception, imagery, or transfer analysis is
  authorized pending the provenance/timing audit, a recorded protocol
  decision, and explicit data-access authorization. The v2 failure remains
  preserved; an approved, versioned revised analysis would be a separate
  analysis and would not establish that v2 was mistaken.
- THINGS-EEG2 development may proceed separately using fixed,
  leakage-resistant splits. It must not be described as cross-dataset
  transfer.
- The advisor decision and bounded audit are recorded in
  [`decisions.md`](./decisions.md) and [`results-log.md`](./results-log.md).

## Locked v2 gate summary

All session-level and group-level checks in
[`analysis_plan_locked_v2.md`](./analysis_plan_locked_v2.md) apply:

1. baseline-versus-stimulus balanced accuracy of at least 0.85;
2. baseline-category accuracy inside the fixed-fold label-permutation
   5th-95th interval;
3. linear trial-order and order-plus-previous-class controls inside their
   permutation intervals;
4. at least three of four development participants retained by the gate.

The reproduced gate fails because of the binary positive control, the group
baseline-category control, and the participant eligibility minimum. The
linear-order and order-plus-previous-class group checks pass. Confirmatory
data access remains blocked.

## Dataset and split decisions

- Core dataset: OpenNeuro ds004306, snapshot 1.0.1.
- Categories: penguin, guitar, and flower.
- Development participants: sub-03, sub-010, sub-015, and sub-018.
- Confirmatory participants: sub-08, sub-011, sub-012, sub-013, sub-014,
  sub-016, sub-017, and sub-019.
- Participant is the split unit; sessions for sub-015 remain in the
  development cohort.

THINGS-EEG2 and cross-dataset transfer are not treated as implemented
experiments until their source data, event mappings, image-identity metadata,
and software pipeline have been audited.

## Decision log

| Date | Decision | Evidence | Status |
|---|---|---|---|
| 2026-12-27 | Lock v2 numeric sanity gates | Development-only controls | Active |
| 2026-12-27 | Keep confirmatory participants unopened | Predeclared boundary | Active |
| 2026-12-31 | Preserve the failed v2 gate; pause new confirmatory ds004306 analyses pending audit and approval | Reproduced gate and advisor decision | Active |
| 2026-12-31 | Permit documentation, software tests, general pipeline work, and separately labeled THINGS-EEG2 development | Advisor decision | Active |

