# Risk and Scope

## Core scope

The finishable core scope is:

1. ds004306 data and event audit;
2. reproducible perception/imagery loading and preprocessing;
3. leakage-audited grouped splits;
4. regularized logistic baseline and EEGNet;
5. balanced accuracy, retrieval metrics where applicable, and permutation
   controls;
6. senior-project report and tests.

THINGS-EEG2-only development may proceed separately once its source release,
license, event/category mappings, image identities, and official split are
verified. Cross-dataset transfer remains a separate experiment and must not
be claimed from THINGS-only development.

## Stretch scope

CLIP alignment, Alljoined-1.6M, other datasets, pretrained EEG foundation
models, hardware-specific models, image reconstruction, and image generation
remain out of scope unless the core pipeline and predeclared protocol justify
adding them.

## Current risks

| Risk | Evidence | Fallback or control |
|---|---|---|
| Pre-stimulus category predictability | Locked v2 baseline category result fails the group interval | Keep H1/H2 stopped; investigate only the documented pre-stimulus controls |
| Sequence leakage | Trial-order control was tested and session-specific departures were found | Use mandatory sequence controls and blocked folds |
| Weak binary positive control | Group mean 0.753, below 0.85 | Exclude failed sessions and do not proceed to category claims |
| Potential backward filter smearing | Continuous low-pass uses MNE's zero-phase default before epoching | Treat as a plausible mechanism only; any sensitivity analysis is exploratory and separate from locked v2 |
| No unique picture ID | Local event tables contain category/complexity but no picture ID | Do not claim picture-held-out or exact-image generalization |
| Dataset participant-count discrepancy | 12 TSV/folders/sessions in one record and 13 in README | Use verified folder/TSV inventory and report discrepancy |
| Missing raw `.fdt` companions | Sub-03 and sub-015 raw `.set` files reference missing external data | Use preprocessed FIF derivatives only |
| Confirmatory data boundary | Fixed cohort and tagged plan guard | Lock code and plan; block confirmatory access |

## Explicit stop conditions

- Do not run locked v2 H1/H2 after its sanity gate failed.
- Do not run new confirmatory ds004306 perception, imagery, or transfer
  analyses until the audit and protocol decision are recorded and data access
  is explicitly authorized.
- Preserve v2 outputs; any revised sensitivity procedure must be
  predeclared, separately versioned, and labeled exploratory or as a new
  analysis.
- Do not tune or add models after a stop caused by the fixed decision gate.
- Do not describe perception versus imagination phase classification as
  imagined-image content decoding.
