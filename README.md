# Visual Mental-Imagery EEG Project

## What this project is intended to do

The project is being refocused on **visual mental-imagery decoding** with a
Muse 2 headset. A participant will be asked to imagine one item from a known
set, such as a table, vase, or flower. The EEG will be recorded during that
imagery period, and a model will eventually choose the matching item from a
library of images to show on screen.

This is a **closed-set classification** goal: the model chooses among the
classes and images supplied for the experiment. It is not currently a system
that reconstructs an arbitrary, detailed image directly from a person's
thoughts. Selecting a stored flower picture after predicting “flower” is a
different and more bounded problem than generating a new flower image from
EEG.

## How to interpret the intended results

Each class needs many labeled EEG trials, not one supposedly unique waveform.
EEG is noisy and varies with the participant, session, attention, eye movement,
imagery strategy, and headset placement. A trained model can only report
whether its measured patterns distinguish the experiment's prompted classes
under the tested conditions.

- **A prediction** is the model's best match among the classes it was trained
  on. It is not proof that the model has read an unrestricted mental image.
- **Accuracy** is meaningful only alongside the number of classes, trial
  counts, chance level, and the evaluation split. For `k` balanced classes,
  random guessing has expected accuracy `1/k`.
- **Held-out sessions or participants** are needed to measure generalization.
  Randomly splitting neighboring trials from one recording can make results
  look better than performance on a later session or a new person.
- **Low or inconsistent performance** is a valid research result. It may show
  that the current task, signal quality, channel coverage, or imagery protocol
  does not support reliable classification.

Muse 2 provides four EEG channels (TP9, AF7, AF8, TP10) at 256 Hz through
BrainFlow. This is a small, mostly temporal/frontal montage rather than
posterior visual-cortex coverage, so its suitability for this research question
must be tested rather than assumed.

## Current implementation status

The proposed software scope and acceptance criteria are tracked in
[`docs/requirements.md`](docs/requirements.md). That document is a draft:
research-protocol and performance decisions still require advisor/team review.

The former SSVEP/EPOC benchmark and its generated reports have been removed
from the active project. Its flicker/stimulation datasets were not labeled
with imagined objects and could not serve as visual-imagery training data.

A first Muse 2 **raw signal-capture utility** is now available at
[`imagen_it/visual_imagery/capture.py`](imagen_it/visual_imagery/capture.py).
It checks the BrainFlow connection, reports the channels and sampling rate
reported by the board, and saves an unlabeled continuous recording. This is a
hardware/connectivity check, **not** the cued imagery experiment or training
pipeline.

### Step-by-step: test Muse 2 raw EEG capture

This checks whether the computer can connect to the headset and record a short
raw EEG file. It does **not** test mental-imagery classification.

1. **Open PowerShell in the project directory:**

   ```powershell
   Set-Location 'C:\Users\hz\Documents\GitHub\Imagine_it\imagine_it'
   ```

2. **Install BrainFlow in the project's virtual environment** (skip this if
   it is already installed):

   ```powershell
   .\.venv\Scripts\python.exe -m pip install brainflow
   ```

3. **Prepare the headset.** Charge and turn on the Muse 2, enable Bluetooth
   on the computer, fit the headset according to its instructions, and close
   any other app currently connected to it. Keep the headset still during this
   short test. If the connection needs a specific Bluetooth address, have it
   ready for step 5.

4. **Check the command is available:**

   ```powershell
   .\.venv\Scripts\python.exe -m imagen_it.visual_imagery.capture --help
   ```

5. **Record ten seconds of raw signal:**

   ```powershell
   .\.venv\Scripts\python.exe -m imagen_it.visual_imagery.capture --output data\muse2_check.npz --seconds 10
   ```

   If you need to specify a Bluetooth address, add
   `--mac-address YOUR_DEVICE_ADDRESS`. The command does not overwrite an
   existing output file; use a new filename for another capture, or add
   `--overwrite` only when you intentionally want to replace the previous
   file.

6. **Check the result.** A successful run should print a connection message
   with the channels and sampling rate, followed by a saved-sample count. For
   this BrainFlow configuration, the expected channel names are TP9, AF7,
   AF8, and TP10, and the expected sampling rate is 256 Hz. Ten seconds should
   produce about 2,560 samples per channel; the exact count can vary slightly.
   The file should be at `data\muse2_check.npz`.

7. **Inspect the saved file** (optional):

   ```powershell
   .\.venv\Scripts\python.exe -c "import numpy as np; d=np.load(r'data\muse2_check.npz', allow_pickle=False); x=d['eeg_raw']; t=d['timestamps']; print('EEG shape (channels, samples):', x.shape); print('Channels:', d['channel_names'].tolist()); print('Rate:', int(d['sampling_rate']), 'Hz'); print('All EEG values finite:', bool(np.isfinite(x).all())); print('Timestamp span:', float(t[-1]-t[0]), 'seconds'); d.close()"
   ```

   Confirm the shape begins with four channels, the channel names and rate
   match the connection message, values are finite, and the timestamp span is
   close to ten seconds. Keep this recording private; EEG data can be
   sensitive.

#### If the connection or capture fails

- **`No module named brainflow`:** repeat step 2 using the project's `.venv`
  Python executable.
- **Connection/prepare-session error:** confirm the headset is on and nearby,
  Bluetooth is enabled, and no other app is using the headset. If automatic
  discovery does not find it, retry with its Bluetooth address in step 5.
- **Output file already exists:** choose a new output filename, or use
  `--overwrite` only if you intend to replace the old capture.
- **Incomplete or non-finite recording:** retry with the headset still and
  nearby. Keep the failed file for troubleshooting rather than treating it as
  a successful capture.

If you encounter an error, keep the full PowerShell error output. A successful
raw capture only proves that a stream was received; it does not establish
electrode quality, label any imagined category, or demonstrate that imagery
can be decoded.

The saved file contains raw EEG, timestamps, channel names, sampling rate, and
capture time; it has no imagery labels and cannot train a classifier.

The cued imagery collection, dataset management, training, evaluation, and
live prediction workflow are **not implemented yet**. There is no Muse 2
imagery dataset in this repository, no validated imagery model, and no
evidence yet that the proposed classes can be decoded from this headset. The
automated Muse 2 tests use a mock BrainFlow board; physical connection and
signal quality still need to be tested with the actual headset. The previous
benchmark tests cover only the preserved SSVEP code.

## What a valid first experiment needs

1. Define a manageable set of imagined classes and provide one or more output
   images for each class.
2. Use a consistent cue and trial protocol. Keep the visual cue out of the
   imagery interval (for example, have an experimenter give an auditory cue,
   then record a fixed imagery window while the participant fixates).
3. Record repeated, labeled trials, with timestamps, participant/session IDs,
   channel names, sampling rate, and the task timing. Include rest or control
   trials if the study design calls for them, but rest is not an image class.
4. Check signal quality and account for artifacts before training.
5. Evaluate with entire sessions held out; later, test on people not used for
   training. Report per-class results and uncertainty, not only one accuracy
   number.
6. Only after the dataset and evaluation are sound, connect predicted classes
   to the supplied image library for display.

No public dataset previously used by this project supplies Muse 2 EEG labeled
with the participant's imagined object. Consequently, the intended training
data will need to be collected for this task or located through separate
research. Existing SSVEP datasets cannot fill this gap.
