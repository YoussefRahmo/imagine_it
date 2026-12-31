# Reproducibility

## Environment

Install the repository requirements:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
```

Dependency versions and the project setup are recorded in
[`requirements.txt`](../requirements.txt) and [`README.md`](../README.md).

## Seeds and configuration

- Legacy demo/config seed: 7.
- Locked analysis/participant split seed: 42.
- Participant split manifest:
  [`participant_split.json`](../configs/participant_split.json).
- Default configuration:
  [`default.yaml`](../configs/default.yaml).

## Existing reproducibility commands

Reproduce the development-only locked sanity gate:

```powershell
.\.venv\Scripts\python.exe -m imagen_it.visual_imagery.time_domain_analysis --repository-root .
```

Without `--sanity-checks-reviewed-and-passed`, the command prints and saves
the gate report and exits nonzero when the gate fails. The flag cannot
override a failed gate.

Reproduce the exploratory v6 response-window analysis:

```powershell
.\.venv\Scripts\python.exe -m imagen_it.visual_imagery.response_window_analysis --repository-root .
```

Reproduce the Stage 0 event audit and legacy null:

```powershell
.\.venv\Scripts\python.exe -m imagen_it.visual_imagery.stage0_diagnostics --permutations 199 --seed 7
```

## Artifact locations

- Development sanity report:
  [`results/time_domain/development_sanity_checks.json`](../results/time_domain/development_sanity_checks.json).
- Development diagnostics:
  [`docs/development_diagnostics/development_diagnostics.json`](./development_diagnostics/development_diagnostics.json).
- v6 response-window results:
  [`docs/response_window_figures/response_window_results.json`](./response_window_figures/response_window_results.json).
- Participant split:
  [`configs/participant_split.json`](../configs/participant_split.json).

## Known reproducibility limits

- Confirmatory participants are intentionally not downloaded or opened.
- Raw data are Git-ignored and may need to be downloaded separately.
- Public-dataset derivatives are already preprocessed; this repository does
  not currently reconstruct raw processing provenance from missing raw `.set`
  companions.
- The unique pictorial stimulus/picture ID is unknown from the local event
  tables, so repeated pictures cannot be grouped at image-identity level.

