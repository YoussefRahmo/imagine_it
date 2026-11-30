# imagen it: SSVEP decoder benchmark

`imagen_it` is primarily an offline benchmark for comparing EEG decoders for
steady-state visual evoked potentials (SSVEPs). It also includes an initial
live EPOC capture and CCA preview tool. Given epoched EEG trials and the
stimulus frequency for each trial, the benchmark evaluates several classifiers,
summarizes accuracy and estimated information transfer rate (ITR), and ranks
models under configurable dataset and hardware assumptions.

This repository is the **decoder-benchmark part** of the broader imagen it
assistive BCI idea. It does not currently implement an end-to-end system for
selecting concepts with EEG and generating images. See
[What this project does not do yet](#what-this-project-does-not-do-yet).

## What it does

The command-line program:

1. Loads simulated EEG, selected public MOABB SSVEP datasets, or a user's
   offline recordings in `.npz` format.
2. Selects configured channel sets and crops each epoch to one or more analysis
   windows, after accounting for visual-onset latency.
3. Evaluates each selected model separately for each subject and setting using
   stratified, within-subject cross-validation.
4. Calculates classification accuracy, ITR, training time, and prediction time.
5. Writes raw and summarized CSV files, Markdown and HTML reports, and (when
   `openpyxl` is installed) an Excel workbook.
6. Recommends a model using weighted rankings, and identifies a reference
   dataset according to the configured dataset weights.
7. Separately, can connect to a live EPOC through EMOTIV Cortex or directly
   through its paired USB receiver, display rolling CCA frequency guesses, and
   save a continuous EEG stream.

The benchmark is for offline comparison and experimentation. A successful
benchmark is not evidence that the models are ready for real-time use or that
they will work reliably for a particular person.

## Quick start

Requires Python 3.10 or newer. From this repository's directory:

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pytest -q
```

Run the default simulated benchmark:

```powershell
python run.py
```

This uses the `SYNTHETIC` dataset, default analysis windows of 1, 2, and 3
seconds, and all available models. The default simulation is deliberately
signal-rich to exercise the pipeline; its scores are not a prediction of
real-world or EPOC performance.

For a small first run on a public dataset:

```powershell
python run.py --datasets MAMEM3 --n-subjects 3 --windows 1 2
```

MOABB may download dataset files the first time a public dataset is used, so
network access may be required. Results are written to `results/` by default.
To open the HTML report automatically, add `--open`.

## Live Emotiv EPOC capture and CCA preview

The project has two separate live-capture commands. For use without a Cortex
setup or EEG-stream license, use the direct USB receiver command below. It uses
the MIT-licensed `openepoc` reader, which targets the original EPOC 1.0.
**Its upstream project has tested Linux and macOS, but explicitly lists Windows
as untested.** The command is implemented for Windows, but it cannot be claimed
to work with your receiver until you run the hardware check on your machine.
Keep Cortex closed while testing so it does not hold the receiver.

The receiver must be the one paired with your headset. The headset's wireless
link is proprietary 2.4 GHz; the reader cannot connect to the headset without
that receiver. It also needs the receiver's USB serial number to derive the
decryption key.

Install the requirements and run a short capture in PowerShell:

```powershell
python -m pip install -r requirements.txt
python -m imagen_it.live_epoc_hid `
  --frequencies 8 9 10 11 `
  --window-s 2 `
  --duration-s 10 `
  --output data\epoc_hid_test.npz
```

By default this uses `O1 O2 P7 P8`; pass `--channels` to select other electrodes,
`--serial` if multiple receivers are connected or Windows does not report the
receiver serial automatically, and `--research-key` only if your headset uses
the research-edition key schema. A successful capture prints
rolling CCA frequency guesses and writes the received EEG values plus packet
counters, contact-quality data, gyro, battery, timestamps, channel names, and
receiver serial to the `.npz` file. The EEG values are raw decoder levels,
**not calibrated microvolts**. The first run should be a short smoke test:
check that samples arrive, contact-quality values change when sensors are
adjusted, and the saved signal is not flat.

This still does not generate or synchronize the flickering targets, record
which target the person is looking at, or calculate accuracy. The output is
continuous and has no trial boundaries or class labels; it is not directly
accepted by the benchmark's `--npz` loader. Physical compatibility and signal
quality are not proven by the automated tests.

### Cortex-based alternative

The existing Cortex command remains available for accounts and installations
that can access the raw EEG stream. It requires EMOTIV Cortex, app credentials,
and an account license that permits the raw `eeg` stream.

Before running it:

1. Install and start EMOTIV Launcher/Cortex, connect the EPOC with its receiver,
   and confirm the headset is connected in Launcher.
2. Register a Cortex application in your EMOTIV developer account. Approve
   access in Launcher when requested; if the command exits before approval,
   run it again after approving.
3. Use an account/license that allows the raw EEG (`eeg`) stream. Cortex
   requires an active session for this stream.
4. Have the target frequencies of your own flickering display ready. The tool
   does not generate or synchronize the display.

Run from the project directory in PowerShell:

```powershell
# Optional: set the client ID for this PowerShell session.
$env:EMOTIV_CORTEX_CLIENT_ID = "your-client-id"

# If credentials are not set in the environment, the tool prompts for them;
# the client secret prompt is hidden.
python -m imagen_it.live_epoc `
  --frequencies 8 9 10 11 `
  --window-s 2 `
  --duration-s 60 `
  --output data\epoc_live_raw.npz
```

By default it uses the posterior electrodes `O1 O2 P7 P8` and starts printing
guesses after it has collected a full analysis window. Use
`--channels AF3 F7 F3 FC5 T7 P7 O1 O2 P8 T8 FC6 F4 F8 AF4` to use all 14
electrodes. If more than one matching headset is connected, provide its ID
with `--headset-id`. If Cortex's certificate is not trusted by Python, use
`--ca-cert PATH_TO_EMOTIV_ROOT_CA.pem`; do not disable certificate checking.
The output file is not overwritten unless `--overwrite` is supplied.

The saved file contains continuous samples in microvolts, Cortex timestamps,
sample counters, interpolation flags, contact-quality values, markers, channel
names, sample rate, and headset ID. It is **not** an epoched dataset accepted
by `--npz`: it has no trial boundaries or class labels. To benchmark a capture,
you still need to mark/segment trials and assign the correct target label to
each epoch. Predictions are model guesses, not validated selections; they
cannot be scored without those ground-truth labels.

## Command-line options

```text
python run.py [options]
```

| Option | Default | Meaning |
|---|---:|---|
| `--datasets NAME [NAME ...]` | `SYNTHETIC` | Datasets to run. Registered public datasets include `MAMEM3`, `Nakanishi2015`, `Wang2016`, and `Kalunga2016`. |
| `--models NAME [NAME ...]` | All installed/available models | Choose from `CCA`, `FBCCA`, `TRCA`, `FBTRCA`, `Riemann`, `CSP_LDA`, and `EEGNet`. EEGNet requires PyTorch. |
| `--n-subjects N` | `3` | Maximum number of subjects loaded from each MOABB dataset. The loader takes the first N subjects in the dataset's subject list. |
| `--windows SECONDS [SECONDS ...]` | `1 2 3` | Analysis-window lengths. A window that does not fit after the onset latency is skipped. |
| `--n-classes K [K ...]` | All dataset classes | Test K targets. If K is smaller than the dataset's class count, targets are selected evenly across the ordered frequency range. |
| `--cv-folds N` | `5` | Maximum number of stratified folds per subject. The actual count is reduced when a class has fewer trials. |
| `--eegnet-epochs N` | `60` | EEGNet training epochs per cross-validation fold. |
| `--min-acc VALUE` | `0.70` | Accuracy threshold used by the model recommendation to distinguish usable from below-threshold scenarios. Supply a fraction, e.g. `0.70` for 70%. |
| `--npz NAME=PATH [...]` | None | Register one or more custom `.npz` datasets for this run. |
| `--weight NAME=VALUE [...]` | Dataset-specific defaults | Override how strongly datasets count in the recommendation. |
| `--out-dir PATH` | `results` | Output directory for reports and CSVs. |
| `--open` | Off | Open the generated HTML report in a browser. |
| `--recommend-only CSV` | None | Skip benchmarking and produce a recommendation/reports from a saved raw results CSV. |

Examples:

```powershell
# Compare several public datasets and target counts.
python run.py --datasets MAMEM3 Nakanishi2015 Wang2016 `
  --n-classes 5 10 20 40 --windows 1 2 3

# Select only two models.
python run.py --datasets MAMEM3 --models CSP_LDA EEGNet

# Use different recommendation weights.
python run.py --datasets MAMEM3 OurEPOC --npz OurEPOC=data/our_epoc.npz `
  --weight MAMEM3=1 OurEPOC=3

# Recompute the recommendation from existing per-subject results.
python run.py --recommend-only results/results_raw.csv --weight MAMEM3=3
```

`--recommend-only` expects the raw results schema produced by this project,
including dataset, model, channel, window, class-count, accuracy, ITR, and error
columns. It reuses the saved measurements; it does not rerun or validate the
benchmark. It still writes reports to `--out-dir` (default `results`), so
existing files there may be overwritten.

## Datasets and channel sets

All loaders produce the same data structure:

- `X`: trials x channels x samples
- `y`: integer class index for each trial
- `subject`: subject ID for each trial
- `freqs`: stimulus frequencies in Hz, ordered by class
- `fs`: sampling rate in Hz
- `ch_names`: channel name for each signal channel

The built-in datasets are:

- `SYNTHETIC`: generated signals and noise; runs without downloads and is
  intended for a pipeline smoke test.
- `SYNTHETIC_HARD`: a lower-signal version of the same kind of simulation.
- `MAMEM3`, `Nakanishi2015`, `Wang2016`, and `Kalunga2016`: public datasets
  loaded through MOABB. Non-frequency labels such as rest are removed. The
  benchmark uses the first requested subjects, not a random subject sample.
- A user-registered `.npz` dataset; see
  [Adding your own epoched data](#adding-your-own-epoched-data).

The default channel sets in `imagen_it/config.py` are:

| Set | Requested channels | Used for recommendation? |
|---|---|---|
| `EPOC_posterior_4` | O1, O2, P7, P8 | Yes |
| `EPOC_all_14` | AF3, F7, F3, FC5, T7, P7, O1, O2, P8, T8, FC6, F4, F8, AF4 | Yes |
| `Optimistic_8` | Oz, O1, O2, POz, PO3, PO4, PO7, PO8 | No |

Channel matching ignores case. Missing channels are warned about and skipped;
if some but not all requested channels exist, the run uses the available
subset. Therefore check `n_ch` in the output rather than assuming a set name
means every requested channel was present. A set with no matching channels is
skipped. Only the channel-set names in `Config.epoc_channel_sets` contribute
to the recommendation; by default these are the two EPOC sets, not
`Optimistic_8`.

## How evaluation works

For every dataset, the benchmark forms scenarios from channel set, window
length, target count, and subject. It applies the following steps:

1. Crop each epoch to the requested window starting at the configured visual
   latency. The default latency is 0.14 seconds and the default sampling rate
   is 128 Hz. For MOABB datasets, the loader accounts for the epoch's start
   offset and crops only the remaining delay; if an epoch starts at or after
   the configured latency, no additional latency crop is needed.
2. Keep the requested target classes. When fewer than all classes are
   requested, classes are distributed across the frequency range and labels
   are remapped to consecutive indices.
3. Split each subject's trials into stratified folds. Each fold trains on some
   trials and tests on held-out trials from the **same subject**. It is not
   cross-subject validation.
4. Average accuracy over folds for each subject, and record total fit time and
   prediction time across folds.
5. Calculate ITR from accuracy, target count, and `window length + gaze time`.
   The default gaze-shift allowance is 0.5 seconds.

The actual fold count is at most `--cv-folds` and at most the smallest number
of trials available for any included class. Scenarios with fewer than two
trials in a class cannot be cross-validated and are skipped. Individual model
errors are recorded in the results so that one failure does not stop the rest
of the benchmark. Dataset loading failures are logged and skipped; if no
dataset produces results, the run ends with an error.

### Models

| Name | What it compares/learns | Calibration needed? |
|---|---|---|
| `CCA` | EEG against sine/cosine reference signals at each target frequency and its harmonics. | No |
| `FBCCA` | CCA scores combined across frequency sub-bands. | No |
| `TRCA` | Class-specific spatial filters and templates learned from repeatable calibration trials. | Yes |
| `FBTRCA` | TRCA combined across frequency sub-bands. | Yes |
| `Riemann` | Narrow-band covariance features mapped to tangent space and classified with logistic regression. | Yes |
| `CSP_LDA` | One-vs-rest narrow-band spatial filters, log-power features, and LDA. | Yes |
| `EEGNet` | A compact convolutional neural network trained on the calibration trials; requires PyTorch. | Yes |

The model implementations and builders are in `imagen_it/models.py`. Each
model is instantiated afresh inside each fold, so learned models are trained
only on that fold's training trials. CCA and FBCCA do not fit parameters from
the training trials.

## Understanding the results

### Accuracy and chance

Accuracy is the fraction of held-out trials classified correctly. The chance
level for K equally selectable targets is `1 / K` (for example, 20% for five
targets and 10% for ten targets). Accuracy at chance is not useful decoding.
The formatted report colours accuracy red at or below chance and progressively
greener above chance. A red/green colour is a visual aid, not a statistical
significance test.

### ITR

ITR is the Wolpaw information-transfer-rate estimate in bits per minute. For
accuracy `p`, K targets, and selection duration `T`, the implementation uses:

```text
bits per selection =
  log2(K) + p*log2(p) + (1-p)*log2((1-p)/(K-1))
ITR = bits per selection * 60 / T
T = analysis window in seconds + configured gaze-shift time
```

ITR is set to zero when accuracy is at or below chance. At perfect accuracy,
the information per selection is `log2(K)` bits. Here `T` includes the analysis
window and the configured 0.5-second gaze shift by default; it does not include
measured display, acquisition, processing, feedback, or user interaction
latency. Treat ITR as a comparable estimate under these assumptions, not as
measured application throughput.

### Tables and columns

`report.html` and `report.xlsx` present one compact table per dataset, channel
set, and target count. Rows are models; each analysis window has an accuracy
and ITR column. The outlined/bold ITR is the top ITR for that window in that
table. This per-window winner is not necessarily the overall recommended
model.

The per-dataset `results_<dataset>.csv` is aggregated across subjects. Important
columns:

| Column | Meaning |
|---|---|
| `channels`, `n_ch` | Requested channel-set name and number of channels actually used. |
| `window_s`, `n_classes`, `chance` | Analysis duration, target count, and `1 / n_classes`. |
| `acc`, `acc_std` | Mean accuracy across subject-level results and its between-subject standard deviation. |
| `itr` | Mean of subject-level ITR values. |
| `fit_s` | Mean training time per subject, summed across that subject's folds. |
| `pred_ms` | Mean prediction time per trial. Timing depends on hardware and software environment. |
| `n_subjects` | Number of subjects contributing to the summary. |
| `n_failed` | Number of subject/model runs with a recorded model error. |

`results_raw.csv` retains one row per subject, model, channel set, window, and
target count. It is the file to keep when you want to recompute the
recommendation with different weights or an accuracy threshold. Its `error`
column is empty for successful runs and contains a short error message for a
failed model run; failed runs have missing accuracy and ITR.

`report.md` contains the recommendation, ranking, dataset summary, and
per-dataset summary tables. The HTML/Excel reports prioritize readability; use
the CSVs for detailed analysis and reproducibility.

### How the recommendation is calculated

The recommendation is a ranking rule, not a learned predictor of real-world
success:

1. A scenario is a dataset + eligible channel set + window + target count.
   Subject-level results are averaged within each scenario and model.
2. For every scenario, models at or above `--min-acc` (default 70%) are ranked
   ahead of models below the threshold. Within each group, higher mean ITR is
   better. A model missing from a scenario or whose runs failed is ranked
   last.
3. Each model receives a rank in each scenario. Its final `weighted_rank` is
   the mean of those ranks weighted by dataset weight; lower is better. A
   dataset with more evaluated scenarios contributes more weighted-rank
   entries.
4. The summary also shows `mean_acc`, `mean_itr`, and `usable_share`. These
   are descriptive averages/fractions and are not the ranking rule by
   themselves. A recorded scenario on a recommendation-eligible EPOC channel
   set counts toward `usable_share` only when all its subject runs for that
   model succeeded and its mean accuracy met the threshold; recorded failures
   count as unusable. Missing scenario/model combinations rank last but are
   not included in this fraction.
5. The reference dataset is the highest-weight dataset among those with
   usable results. If weights tie, the dataset whose model ranking agrees
   more with the overall ranking is preferred. It is a choice of which
   dataset to emphasize, not proof that its results are representative.
6. The reported best setting is the winning model's highest-scoring setting
   on the reference dataset, with the accuracy threshold applied first. If the
   winning model has no successful results there, its best available setting
   from another dataset is shown and identified in the summary.

Default weights are `MAMEM3=2`, `OurEPOC=3`, and `1` for other datasets. An
unlisted dataset gets weight 1.0. Override them with `--weight NAME=VALUE`.
Weights encode project assumptions about relevance to the intended hardware;
they are not estimated from data. The 70% threshold is also a configurable
project choice, not a clinically validated usability boundary.

## Adding your own epoched data

Save a NumPy `.npz` file with:

- `X`: numeric array shaped `(trials, channels, samples)`.
- `y`: integer-dtype class index per trial, from 0 to number-of-classes minus
  1. Floating-point labels are rejected. Class indices must correspond to
  `freqs` in increasing-frequency order.
- `freqs`: actual rendered stimulus frequencies in Hz, one per class.
- `fs`: sampling rate in Hz.
- `ch_names`: channel names, one per channel in `X`.
- `subject` (optional): subject ID per trial. If omitted, all trials are
  treated as one subject.

The epochs should contain the time interval expected by the configured latency
and analysis windows. The `.npz` loader applies the default 0.14-second latency
unless the loader is changed; it does not infer acquisition or stimulus timing.
Make sure the epoch labels, frequencies, units, channel names, and sampling
rate are correct before interpreting any score.

Example:

```powershell
python run.py --datasets MAMEM3 OurEPOC `
  --npz OurEPOC=data/our_epoc.npz --n-subjects 3 --windows 1 2
```

For a custom data format, implement a loader that returns an `EEGDataset` and
register it with `@register_dataset("Name")` in
`imagen_it/datasets.py`. For a new decoder, implement the model interface
(`fit` and `predict`) and add a builder to `MODEL_BUILDERS` in
`imagen_it/models.py`.

## What this project does not do yet

The repository includes an experimental live capture/CCA preview, but the
benchmark itself still evaluates **offline epoched data**. In particular, it
does not yet provide:

- A flickering display, stimulus timing/marker integration, or a method to
  compare live guesses against the target the user was instructed to view.
- A hardware-tested, production-ready EPOC pipeline. The Cortex integration
  has not been verified against a physical headset in automated tests.
- A user-facing assistive BCI interface, concept grid, or guided calibration
  workflow.
- Selection and composition of visual concepts into a natural-language
  prompt, LLM integration, image generation, or accept/retry/edit interaction.
- A full EPOC hardware validation study. Offline benchmark channel sets model
  assumed hardware availability; they do not prove that the channels or
  performance are suitable for a particular user.
- Cross-subject or cross-session generalization evaluation. The current
  validation splits trials from the same subject into train and test folds.
- Hyperparameter tuning, nested validation, statistical significance tests,
  confidence intervals, or a formal study of robustness across sessions,
  devices, and users.
- Comprehensive EEG/data-quality checks or artifact rejection. The input
  validator checks basic array dimensions and label bounds, but does not
  establish that signals are clean or every class is adequately represented.
  Chance and ITR use an equal-target assumption and are not adjusted for class
  imbalance.
- A calibrated real-time throughput measure. ITR uses a fixed gaze-shift
  allowance and omits the rest of the interaction cycle.

The test suite primarily checks that the pipeline and models run on synthetic
data, that the recommendation behaves on a small example, and that reports
can be written. Passing tests does not establish scientific validity or
real-world usability. Public-dataset results also depend on the exact dataset
version, MOABB behavior, subject selection, environment, and run settings.

Files already present in `results/` are generated snapshots, not a guarantee
that they correspond to the current code or default settings. Rerun the
benchmark and retain its configuration/command alongside any results you
intend to cite.

## Project layout

| Path | Responsibility |
|---|---|
| `run.py` | Command-line options, run orchestration, and report invocation. |
| `imagen_it/config.py` | Defaults, channel sets, EPOC channel assumptions, weights, and thresholds. |
| `imagen_it/cortex.py` | Cortex JSON-RPC/WebSocket response routing and EEG sample parsing. |
| `imagen_it/datasets.py` | Dataset container/registry and synthetic, MOABB, and `.npz` loaders. |
| `imagen_it/signal_utils.py` | Filtering, latency/window cropping, channel selection, and target subsetting. |
| `imagen_it/live_epoc.py` | Live EPOC capture, rolling CCA guesses, and raw capture export. |
| `imagen_it/models.py` | Decoder implementations and model registry. |
| `imagen_it/benchmark.py` | Per-subject cross-validation and raw result rows. |
| `imagen_it/metrics.py` | Wolpaw ITR calculation. |
| `imagen_it/recommend.py` | Weighted model ranking, reference dataset, and recommendation summary. |
| `imagen_it/report.py` | Aggregated CSV and Markdown output. |
| `imagen_it/formatted_report.py` | Styled HTML and Excel reports. |
| `tests/test_smoke.py` | Synthetic pipeline, model, recommendation, and report smoke tests. |
| `tests/test_docstrings.py` | Enforces docstrings on functions/methods and rejects lambdas. |

## Tests

Run the tests from the project directory:

```powershell
python -m pytest -q
```

The smoke tests use synthetic data for speed and do not download or benchmark
the public datasets. EEGNet's test is skipped when PyTorch is unavailable.
