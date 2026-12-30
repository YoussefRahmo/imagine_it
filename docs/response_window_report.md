# When Does the Brain Respond, and When Can We Decode the Picture Category?

## Plain-language answer

This is a **perception-only, development-only exploratory** analysis of five
fixed sessions from OpenNeuro ds004306. The plan guard remained on
`analysis-plan-v2`. The separate locked v2 H1/H2 confirmatory searches were
not run; the time-resolved category analysis reported here is exploratory
and does not authorize confirmatory access.

The posterior EEG average shows an evoked response in four sessions. The
participant-equal average has its strongest signed peak at **328 ms** after
the BIDS picture marker. Its broad half-peak range is **281-406 ms**. The
estimated response timing is uncertain: the participant-bootstrap 95%
interval for peak latency is **109-563 ms**, and intervals for the
half-peak-window boundaries are wide.

The time-resolved category analysis does **not** identify a reliable
penguin/guitar/flower window. None of the four participant-level
cluster-permutation tests (posterior/all-channel by shrinkage LDA/logistic
regression) found a significant category cluster. The category
leave-one-participant-out (LOPO) procedure therefore had no category window
to transfer and no category-derived held-out accuracy to report. This is a
valid negative/uncertain result, not a reason to select the highest
single-time score.

The label-free LOPO response windows overlap around **281-391 ms** for the
primary posterior montage. This is a candidate *response* interval, not a
category-decoding optimum. With the window selected from the other
participants, posterior shrinkage-LDA accuracy averaged **0.364** in the
response window versus **0.339** in its matched pre-stimulus window. The
participant-equal post-minus-pre difference was **0.025**, bootstrap 95% CI
**[-0.028, 0.085]**. The interval includes zero.

## What was analyzed

- Fixed development sessions: `sub-03/ses-03`, `sub-010/ses-01`,
  `sub-015/ses-01`, `sub-015/ses-02`, and `sub-018/ses-01`.
- Task: **perception** only. The session counts are 150, 150, 109, 150, and
  90 trials; exact class counts are in Table 1 and the result JSON.
- Primary channels: the predeclared 39-channel posterior set. Secondary
  comparison: all 124 EEG channels.
- Category models: shrinkage LDA and logistic regression only. Input is
  posterior/all-channel voltage averaged within a five-sample (78 ms) window,
  slid one sample (15.6 ms) at a time from -0.5 to +1.0 seconds.
- Category folds: up to five class-balanced contiguous trial blocks,
  five-trial training gap, deterministic balanced training, and a
  fold-local `StandardScaler`. The test-label permutation bands shuffle
  held-out labels within those fixed folds against fixed out-of-fold
  predictions; they **do not refit a classifier for each permutation**.
- Binary response control: shrinkage LDA on five-sample averages, comparing
  paired pre-stimulus and post-onset windows. Both members of a trial pair
  stay in the same contiguous pair fold; gap is five pairs.
- ERP baseline correction uses `[-0.2, 0)` only. Per-timepoint t-tests are
  uncorrected; response-cluster p-values use two-sided trial-wise
  sign-flip cluster permutation (199 permutations).
- The full exact folds, scores, null draws, cluster tests, and LOPO details
  are in [`response_window_figures/response_window_results.json`](./response_window_figures/response_window_results.json).

**What this means:** every reported result is from real development EEG and
the stated perception task. The result is exploratory because the timing
rules and thresholds were considered after inspecting development data. A
proposed v3 protocol is in
[`analysis_plan_draft_v3.md`](./analysis_plan_draft_v3.md); it is a draft,
not a lock or authorization to open confirmatory EEG.

## 1. Label-free response timing (W1)

The label-free evoked waveform averages all perception trials together; it
does not use the flower/guitar/penguin labels. GFP is the across-channel
spread of the evoked waveform. A session's pointwise onset is the first of
three consecutive post-onset samples with an uncorrected two-sided
one-sample t-test `p < .05`. The cluster column is the stricter,
multiple-comparison-aware two-sided cluster-permutation result.

| Development session | Trials (flower/guitar/penguin) | Posterior pointwise onset | Posterior peak latency | Posterior half-peak interval | Significant posterior response clusters |
|---|---:|---:|---:|---:|---|
| sub-03/ses-03 | 50/50/50 | 172 ms | 344 ms | 219-641 ms | 172-734 ms, p=.005 |
| sub-010/ses-01 | 50/50/50 | 281 ms | 328 ms | 281-375 ms | 281-406 ms, p=.010; 453-562 ms, p=.025 |
| sub-015/ses-01 | 35/39/35 | 0 ms* | 328 ms | 266-375 ms | 78-188 ms, p=.010; 250-609 ms, p=.005; 625-703 ms, p=.015; 734-797 ms, p=.030 |
| sub-015/ses-02 | 50/50/50 | 63 ms | 344 ms | 281-391 ms | 63-188 ms, p=.010; 234-594 ms, p=.005 |
| sub-018/ses-01 | 34/29/27 | 656 ms | 109 ms | 16-156 ms | None |

`*` The 0 ms pointwise estimate is not a robust onset claim: it fails the
50 ms lower bound proposed for the v3 response gate, and onset selection
from uncorrected pointwise tests can be noisy. Prefer the cluster interval.
The numerical session peaks and intervals are computed from the 39-channel
signed posterior average; single-channel peaks reported in the earlier
diagnostic report are a different summary.

**What this means:** four sessions have at least one posterior response
cluster in the 199-permutation test; sub-018 does not. The response is
visible, but its timing and width vary substantially across people and
sessions.

### Group posterior timing

| Measure | Estimate | Participant-bootstrap 95% interval |
|---|---:|---:|
| First three-sample run significant in the group-mean pointwise test | 469 ms | Not defined for this pointwise statistic |
| Mean of the session-level onset estimates, averaging sub-015's sessions first | 285 ms | 94-535 ms |
| Group-average peak latency | 328 ms | 109-563 ms |
| Group-average half-peak start | 281 ms | 16-281 ms |
| Group-average half-peak end | 406 ms | 156-703 ms |

Intervals resample the four participants, not individual trials. The group
onset from a pointwise test and the mean of participant onset estimates are
different summaries and should not be conflated.

**What this means:** a broad response around 0.28-0.41 seconds is a useful
working description, not a precise universal latency. With only four
participants, the bootstrap interval remains wide.

### Group ERP and global field power

![Participant-equal posterior ERP and GFP with participant-bootstrap 95% bands](./response_window_figures/response_group_posterior.png)

**What this means:** the group posterior waveform rises after the BIDS
marker and peaks around 328 ms, but its participant-bootstrap band is wide.
This supports a group-level response pattern; it does not establish a
category-specific signal.

### Session ERP and GFP figures

![sub-03/ses-03 pooled perception ERP and GFP](./response_window_figures/response_sub-03_ses-03_posterior.png)

**What this means:** sub-03/ses-03 has a significant posterior response
cluster from about 172 to 734 ms; the wide range cautions against claiming a
sharp onset.

![sub-010/ses-01 pooled perception ERP and GFP](./response_window_figures/response_sub-010_ses-01_posterior.png)

**What this means:** sub-010/ses-01 shows two separated significant
posterior response intervals rather than one uninterrupted response.

![sub-015/ses-01 pooled perception ERP and GFP](./response_window_figures/response_sub-015_ses-01_posterior.png)

**What this means:** this session has several significant response clusters,
including the broad interval around the group peak; the pointwise 0 ms onset
should not be interpreted literally.

![sub-015/ses-02 pooled perception ERP and GFP](./response_window_figures/response_sub-015_ses-02_posterior.png)

**What this means:** sub-015's second session also contains early posterior
response clusters, but the measured ranges are not identical between
sessions.

![sub-018/ses-01 pooled perception ERP and GFP](./response_window_figures/response_sub-018_ses-01_posterior.png)

**What this means:** the posterior average has a small early peak, but no
response cluster survives the session-level test; evidence for a reliable
pooled response in this session is weaker.

All-channel ERP/GFP figures are also saved for each session. The signed mean
over the entire 124-channel scalp can cancel because electrodes have
opposite polarities; use the all-channel GFP, rather than the signed whole
scalp average, to discuss response magnitude. Posterior and all-channel
category and binary figures are listed in the [figure directory](./response_window_figures/).

## 2. Time-resolved binary response control

The v2 long-window/high-dimensional binary classifier averaged 0.753 across
participants and passed the `0.85` threshold in only one of five sessions.
The v6 replacement is a low-dimensional posterior shrinkage-LDA control:
each five-sample picture window is compared with the same trial's
five-sample baseline window. Accuracy is maximized over the prespecified
post-onset time positions, so the maximum is descriptive and can be
optimistic.

| Session | Best posterior window | Best balanced accuracy | Binary chance | Test pairs; folds; gap |
|---|---|---:|---:|---|
| sub-03/ses-03 | 375-453 ms | .783 | .500 | 150; 5; 5 pairs |
| sub-010/ses-01 | 297-375 ms | .790 | .500 | 150; 5; 5 pairs |
| sub-015/ses-01 | 250-328 ms | .913 | .500 | 109; 5; 5 pairs |
| sub-015/ses-02 | 313-391 ms | .873 | .500 | 150; 5; 5 pairs |
| sub-018/ses-01 | 594-672 ms | .594 | .500 | 90; 5; 5 pairs |

**What this means:** the short-window control is above .85 in two sessions,
not all sessions. The time-local classifier is a useful timing diagnostic,
but its best score is selected across many overlapping windows and is not
itself an unbiased positive-control pass.

![Time-resolved paired baseline-versus-picture accuracy, posterior channels](./response_window_figures/time_resolved_binary_posterior.png)

**What this means:** the participant-equal mean rises after onset and is
strongest around the visual-response interval, while sub-018 stays much
closer to the 0.50 chance line.

![Time-resolved paired baseline-versus-picture accuracy, all channels](./response_window_figures/time_resolved_binary_all.png)

**What this means:** using all 124 channels gives a similar broad trend, but
it does not remove the weak sub-018 result. The posterior montage remains
the primary analysis.

### What happened with sub-018?

The older long-window binary score was **.550**. The new posterior
time-resolved maximum is **.594** at **594-672 ms**, only 0.094 above binary
chance and chosen as the best of many windows. The all-channel maximum is
.589 at 672-750 ms. The label-free posterior average peaks at 109 ms, but
its session-level response cluster is not significant; its first
three-sample uncorrected pointwise run is late at 656 ms.

**What this means:** the short-window method improves the best number only
slightly and does not resolve the weak control. A small early ERP peak is
not enough to show that this session has a stable, trial-level response.
The original .55 could reflect a long/high-dimensional classifier that was
not well suited to the signal, but the current evidence cannot establish
that explanation.

## 3. Time-resolved category decoding (W2)

The main plot below shows the primary posterior shrinkage-LDA result. It
includes participant curves, participant-bootstrap group band, fixed-fold
permutation null band, and the 1/3 chance line. The four saved group figures
cover posterior/all channels and shrinkage LDA/logistic regression. Each
development session also has its own detailed curve for each channel/model
combination.

![Posterior-channel shrinkage-LDA category accuracy over time](./response_window_figures/categories_posterior_shrinkage_lda.png)

**What this means:** curves fluctuate around 1/3, and no continuous
post-onset interval passed the participant-level cluster test. The highest
point is not evidence for a usable time window.

| Session | Posterior shrinkage-LDA pre mean | Posterior shrinkage-LDA post mean | Highest post-onset point (time) | Pre samples outside own 5th-95th null |
|---|---:|---:|---:|---:|
| sub-03/ses-03 | .362 | .312 | .480 (234 ms) | 13/32 (10 high, 3 low) |
| sub-010/ses-01 | .325 | .376 | .508 (594 ms) | 2/32 (1 high, 1 low) |
| sub-015/ses-01 | .321 | .393 | .484 (469 ms) | 2/32 (1 high, 1 low) |
| sub-015/ses-02 | .306 | .345 | .493 (297 ms) | 4/32 (all low) |
| sub-018/ses-01 | .350 | .319 | .462 (656 ms) | 4/32 (all high) |

All scores use five-sample (78 ms) windows, one-sample steps, the same
class-balanced blocked folds for every time point, a five-trial gap, and
fold-local scaling. Category trial counts and exact train/test indices for
each session are in the result JSON.

**What this means:** the old .384 baseline result does not appear as a
uniform above-chance offset across all four people. It is concentrated in
sub-03 and in a few participant/time intervals; most session-pre means are
near chance. Overlapping windows are strongly correlated, so the 32
pre-stimulus points are not 32 independent tests. Neither this pattern nor
the isolated null-band excursions identify a cause.

### Group cluster-permutation results

The one-sided cluster-forming threshold was `t(3)` at alpha .05; inference
used 199 participant sign-flip permutations. Candidate clusters are listed
even when they are not significant. Because **no category cluster was
significant**, there is no valid category-cluster boundary to bootstrap;
the requested cluster start/end confidence intervals are therefore **not
defined**, rather than estimated from a nonsignificant interval.

| Channels/model | Candidate cluster ranges and cluster p-values | Significant post-onset cluster |
|---|---|---|
| Posterior / shrinkage LDA | 203-297 ms p=.375; 562-641 ms p=.938; 594-672 ms p=.938; 625-703 ms p=.938; 656-734 ms p=.938 | None |
| Posterior / logistic regression | -469 to -391 ms p=.812; -375 to -297 ms p=.375; 234-328 ms p=.188 | None |
| All channels / shrinkage LDA | 500-578 ms p=.938 | None |
| All channels / logistic regression | 250-328 ms p=.625; 500-578 ms p=.875; 562-641 ms p=.875 | None |

**What this means:** the apparent local peaks do not form statistically
reliable participant-level clusters. The category-decoding question remains
unanswered by this development sample.

### Pre-stimulus pattern

The pre-stimulus primary posterior LDA group mean is **.338**, close to
chance. Participant pre means range from .306 to .362. Sub-03 has several
above-null positions, including a contiguous run; sub-010 and sub-015 have
only a few scattered departures; sub-015/ses-02's departures are below its
null; sub-018 has four above-null positions. The participant-level cluster
test did not find a significant pre-stimulus category cluster.

**What this means:** the previous .384 high-dimensional baseline estimate is
not reproduced as a consistent all-participant time-course offset. The new
results are more consistent with participant-specific excursions or
instability than a constant group drift, but the data do not establish why.

## 4. Window choice without double-dipping

### Category-derived LOPO window

For each participant, the category window was to be selected by a
significant positive cluster in the other three participants, then evaluated
with the held-out participant's fixed blocked folds. None of the four
training groups had a significant post-onset category cluster. Therefore
the LOPO procedure selected **no category window** for any held-out person.
The all-data category-selected comparator is also unavailable because the
all-data category tests had no significant cluster.

![Posterior category-cluster LOPO window result](./response_window_figures/lopo_window_posterior_shrinkage_lda.png)

**What this means:** the empty result is intentional. It prevents choosing a
window just because one short interval happened to score highest.

### Label-free response-window LOPO

For each held-out person, the posterior half-peak response window was
derived from the other three participants' ERP curves only. Posterior
shrinkage-LDA produced these held-out results:

| Held-out participant | Window from other participants | Held-out post BA | Matched pre BA | Post minus pre |
|---|---:|---:|---:|---:|
| sub-010 | 266-609 ms | .427 | .317 | +.110 |
| sub-015* | 281-422 ms | .376 | .355 | +.021 |
| sub-018 | 281-406 ms | .332 | .319 | +.013 |
| sub-03 | 281-391 ms | .321 | .366 | -.044 |

`*` The two sub-015 sessions are scored separately with the same blocked
fold rules and averaged equally for this participant-level row. Each session
uses up to five class-balanced contiguous folds, a five-trial gap, and
fold-local scaling; exact class counts, test folds, and indices are saved in
the JSON.

The mean held-out difference is **+.025**, bootstrap 95% CI
**[-.028, +.085]**. The intersection of the four label-free posterior
windows is **281-391 ms**. The broad window for sub-010 shows the variability
from leaving out only one of four participants.

**What this means:** the response timing is more consistent across three
people than the fourth, and the held-out category gain is small and
uncertain. The interval includes no gain over matched baseline.

![LOPO label-free posterior response windows and held-out accuracy](./response_window_figures/lopo_response_window_posterior_shrinkage_lda.png)

**What this means:** each horizontal line is a window selected without that
person. The held-out scores vary; the dotted all-data comparator is not an
independent estimate.

The all-data selected posterior response window is **281-422 ms**. Its
participant-equal shrinkage-LDA post-minus-pre difference is approximately
**-.001**, compared with the LOPO **+.025** estimate. This small-sample
difference is not a reliable estimate of optimism; it demonstrates why the
all-data selected result should not be treated as held-out validation.

The corresponding posterior logistic-regression LOPO difference is **+.033**
(bootstrap 95% CI **[-.012, +.113]**). All-channel secondary response
windows are wider (LOPO ranges roughly 172-625 ms using GFP); their held-out
post-minus-pre intervals also include zero. The full values are in the JSON
under `leave_one_participant_out`.

**What this means:** posterior shrinkage LDA is the prespecified primary
analysis; logistic regression and all channels are comparison results and
do not provide stronger, consistent evidence.

## 5. Overall interpretation and limits

- **When does the brain respond?** The group posterior signed average peaks
  near 328 ms. A working half-peak interval is 281-406 ms, with wide
  participant-bootstrap uncertainty. Four of five sessions have at least
  one significant posterior response cluster; sub-018 does not.
- **When is category decodable?** No reliable window was identified by the
  participant-level cluster tests.
- **What is the ideal category window?** This analysis does not support one.
  The label-free response range 281-391 ms is only a candidate for a future
  prespecified evaluation, not proof that categories are decodable there.
- **Why is sub-018's control weak?** The best short window is .594, but it
  was selected across many times, remains close to .50 chance, and its
  posterior label-free response cluster is not significant. The new control
  does not resolve the weak result.
- **How much does timing vary?** LOPO posterior response-window endpoints
  vary: start 266-281 ms, end 391-609 ms. Four development participants
  provide only a rough estimate.

Development results are biased for confirmatory claims because the analysis
was designed after inspecting these development sessions. The data are
preprocessed EEG from a 124-channel cap; these analyses do not demonstrate
performance on a consumer headset or reconstruct a particular image.
Confirmatory participants remain unopened. The v2 access guard remains in
force, and no v3 tag was created.

## Five-bullet slide summary

1. **Perception ERP:** the group posterior response peaks around 328 ms; a
   rough response interval is 281-406 ms, but its timing uncertainty is wide.
2. **Response control:** the short, low-dimensional classifier improves
   some sessions; sub-018 remains weak (.594 best, versus .50 chance).
3. **Category decoding:** no participant-level significant category cluster
   was found for either model or channel set.
4. **No optimal category window:** the category LOPO procedure selected no
   window; the label-free LOPO response intervals overlap around 281-391 ms.
5. **Next step:** ask the advisor to review v3; keep confirmatory data
   closed until approval and a new plan lock.
