# Project Decision Log

## 2026-12-31 — ds004306 gate status and authorized work

The v2 sanity gate was reproduced and failed with exit status 1. The reported
binary perception/control mean was 0.753, below the 0.85 criterion. One of
four fixed development participants had a session that passed all session
checks. The group baseline-category balanced accuracy was 0.384, outside the
reported permutation interval of 0.299–0.371. The current evidence does not
establish the cause of the elevated pre-stimulus category-control result.

The v2 gate and its outputs are preserved without modification. No new
confirmatory ds004306 perception, imagery, or transfer analysis is authorized
pending a documented provenance/timing audit and an approved protocol
decision. Documentation, software tests, and pipeline development may
continue without using ds004306 outcomes for tuning. THINGS-EEG2 development
may proceed as a separate dataset experiment under fixed,
leakage-resistant splits; it must not be described as successful cross-dataset
transfer.

The audit must clarify participant/session aggregation, event and epoch
timing, preprocessing/filtering provenance, trial-order structure, and the
exact permutation-interval definition. Any revised analysis must be
versioned and declared before its result is inspected. The existing failed
gate must not be overwritten or described as passed.

### Audit completion conditions before resuming confirmatory ds004306 work

1. Record the unresolved anomaly and the selected diagnostic or revised
   analysis in an advisor-approved protocol.
2. Obtain explicit authorization for the relevant data access.
3. State participant/session aggregation and the permutation interval
   definition unambiguously.
4. Specify any revised procedure before inspecting its results.
5. Preserve the original v2 output; report revised results as a new analysis,
   not as proof that the original gate was mistaken.

### Gate run record

- Repository commit inspected: `1f3e54ad30eab49533200fb339e0b7fe8c4f9b41`.
- Command:
  `.\.venv\Scripts\python.exe -m imagen_it.visual_imagery.time_domain_analysis --repository-root .`
- Gate configuration: locked `analysis-plan-v2`; fixed participant split
  from `configs/participant_split.json`; seed 42; 199 permutations; five
  trial/pair gaps; no `--sanity-checks-reviewed-and-passed` flag.
- Result: exit status 1; gate failed; H1/H2 not run; confirmatory data not
  accessed.
- Saved gate output:
  [`../results/time_domain/development_sanity_checks.json`](../results/time_domain/development_sanity_checks.json).
- Supporting development diagnostics:
  [`development_diagnostics/development_diagnostics.json`](./development_diagnostics/development_diagnostics.json)
  and
  [`development_diagnostics/perception_trial_timeline.csv`](./development_diagnostics/perception_trial_timeline.csv).
- The command's JSON stdout was inspected during the run. No separate
  timestamped console `.log` file was created; the saved JSON output is the
  persistent run record.

