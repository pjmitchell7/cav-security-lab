# CAN-MIRGU timing comparison v1 results

**Run completed:** 2026-09-30 07:19:34 UTC  
**Scope:** exploratory offline analysis of previously inspected, recorded CAN from one anonymized vehicle. This is not live CAN, CARLA, vehicle-safety, fleet-transfer, or deployment validation.

## Question and result

This study asked whether a per-ID early-arrival timing rule, fit on one benign day and calibrated on another, would identify labeled attack behavior while staying quiet on later benign recordings. A whole-bus message-density rule was a simple comparator. Neither is a learned machine-learning model. The per-ID rule fit benign inter-arrival intervals from Day 2; Day 3 supplied the only calibration capture. Fixed 64-frame windows with a 32-frame hop were scored on 45 evaluation captures.

The per-ID rule detected many real-attack-labeled windows at looser cutoffs, but its clean false-positive rate changed by day and remained a substantial alert burden. Its q99.9 calibration false-positive rate was 0.099%, while pooled held-out clean FPR was 0.495%; Day 4 and Day 6 clean FPRs were 1.015% and 1.077%. The whole-bus comparator was quieter on clean data at q99.9 (0.077% pooled), but detected only 0.344% of real-attack-labeled windows and 0.005% of masquerade-labeled windows. The result does not support a generally useful detector or a stable sub-1% false-alarm claim.

## Frozen split and scoring

The frozen contract assigned 48 recordings: 2 Day 2 benign fit files, 1 Day 3 benign calibration file, 9 benign evaluation files from Days 1/4/5/6, and 36 evaluation attack files (26 real, 5 masquerade, 5 suspension). Those assignments cover 126,663,326 frame rows. Day folders are provisional groups, not verified independent sessions. The suspected Day 1/suspension recording relationship was kept together in evaluation.

The per-ID score compares early observed inter-arrival intervals with a per-ID benign reference. The comparator scores the observed whole-bus frame span against its Day 2 reference. Scores were calibrated at q99, q99.5, and q99.9 with the higher quantile and a strict `score > cutoff` decision. The Day 3 calibration capture had 306,481 finite windows and no positive frame labels. Its empirical FPRs were:

| Rule | Quantile | Frozen cutoff | Calibration false alerts | Calibration FPR |
|---|---:|---:|---:|---:|
| Per-ID timing | .99 | 0.865743532 | 3,064 / 306,481 | 0.9997% |
| Per-ID timing | .995 | 0.866801988 | 1,528 / 306,481 | 0.4986% |
| Per-ID timing | .999 | 0.899890968 | 303 / 306,481 | 0.0989% |
| Whole-bus density | .99 | 0.185007150 | 3,063 / 306,481 | 0.9994% |
| Whole-bus density | .995 | 0.216526210 | 1,531 / 306,481 | 0.4995% |
| Whole-bus density | .999 | 0.260671149 | 306 / 306,481 | 0.0998% |

Thresholds were saved before evaluation labels and attack intervals were joined. Timing windows are retrospective batch windows, not a streaming deadline. A six-decimal timestamp representation does not establish physical clock accuracy.

## Clean held-out results

These are window-level false-positive rates on 2,389,611 negative windows from nine benign captures. Episodes/hour merges overlapping flagged window-support intervals within each file; it is a retrospective burden measure, not a notification-system simulation. Occupancy is the fraction of complete, non-gap window time covered by flagged support.

| Rule | Quantile | False alerts / negative windows | Clean FPR | Episodes per recorded hour | Retrospective occupancy |
|---|---:|---:|---:|---:|---:|
| Per-ID timing | .99 | 34,030 / 2,389,611 | 1.4241% | 1,440 | 2.013% |
| Per-ID timing | .995 | 21,649 / 2,389,611 | 0.9060% | 922 | 1.287% |
| Per-ID timing | .999 | 11,830 / 2,389,611 | 0.4951% | 503 | 0.711% |
| Whole-bus density | .99 | 25,144 / 2,389,611 | 1.0522% | 2,149 | 1.542% |
| Whole-bus density | .995 | 11,897 / 2,389,611 | 0.4979% | 1,027 | 0.710% |
| Whole-bus density | .999 | 1,831 / 2,389,611 | 0.0766% | 158 | 0.104% |

At q99.9, per-ID FPR by clean day was Day 1 0.221%, Day 4 1.015%, Day 5 0.651%, and Day 6 1.077%. Whole-bus FPR by the same folders was 0.0769%, 0.0678%, 0.0800%, and 0.0800%. Across individual clean captures, q99.9 FPR ranged from 0.0451% to 1.0774% for per-ID timing and 0.0410% to 0.1285% for whole-bus density. Day names do not prove independent sessions, and pooled rates weight longer files more heavily.

## Attack-capture window results

Each row uses only that population's attack-containing captures. “Background FPR” is false alerts divided by negative windows inside those same captures; it is not the clean-capture FPR. Precision depends on this dataset's label prevalence. Counts are included to make the denominators explicit.

### Real attacks

| Rule | q | TP / positive windows (recall) | FP / negative windows (background FPR) | Precision |
|---|---:|---:|---:|---:|
| Per-ID | .99 | 129,853 / 165,725 (78.35%) | 1,438 / 302,680 (0.475%) | 98.90% |
| Per-ID | .995 | 128,932 / 165,725 (77.80%) | 593 / 302,680 (0.196%) | 99.54% |
| Per-ID | .999 | 96,997 / 165,725 (58.53%) | 0 / 302,680 (0.000%) | 100.00% |
| Whole-bus | .99 | 4,097 / 165,725 (2.47%) | 2,241 / 302,680 (0.740%) | 64.64% |
| Whole-bus | .995 | 1,829 / 165,725 (1.10%) | 841 / 302,680 (0.278%) | 68.50% |
| Whole-bus | .999 | 570 / 165,725 (0.34%) | 150 / 302,680 (0.050%) | 79.17% |

### Masquerade captures

| Rule | q | TP / positive windows (recall) | FP / negative windows (background FPR) | Precision |
|---|---:|---:|---:|---:|
| Per-ID | .99 | 200 / 20,096 (1.00%) | 201 / 49,195 (0.409%) | 49.88% |
| Per-ID | .995 | 82 / 20,096 (0.41%) | 77 / 49,195 (0.157%) | 51.57% |
| Per-ID | .999 | 2 / 20,096 (0.01%) | 0 / 49,195 (0.000%) | 100.00% |
| Whole-bus | .99 | 90 / 20,096 (0.45%) | 271 / 49,195 (0.551%) | 24.93% |
| Whole-bus | .995 | 16 / 20,096 (0.08%) | 83 / 49,195 (0.169%) | 16.16% |
| Whole-bus | .999 | 1 / 20,096 (0.005%) | 13 / 49,195 (0.026%) | 7.14% |

The five real/masquerade pairs share boundary content and are derived comparisons, not independent attack trials.

### Suspension diagnostics

| Rule | q | TP / positive windows | FP / negative windows | Window FPR |
|---|---:|---:|---:|---:|
| Per-ID | .99 | 592 / 30,518 (1.94%) | 1,043 / 62,479 | 1.669% |
| Per-ID | .995 | 238 / 30,518 (0.78%) | 486 / 62,479 | 0.778% |
| Per-ID | .999 | 0 / 30,518 (0.00%) | 14 / 62,479 | 0.022% |
| Whole-bus | .99 | 182 / 30,518 (0.60%) | 787 / 62,479 | 1.260% |
| Whole-bus | .995 | 74 / 30,518 (0.24%) | 435 / 62,479 | 0.696% |
| Whole-bus | .999 | 8 / 30,518 (0.03%) | 98 / 62,479 | 0.157% |

Suspension labels describe intervals with targeted messages absent; they are not proof that each remaining frame is malicious. Treat these as interval diagnostics, not injection-detection recall.

## Event-level checks

For the 30 unambiguous real-injection events (the `Multiple_attacks_2` duplicate interval case is excluded from this event denominator), per-ID timing overlapped 30/30, 29/30, and 28/30 events at q99, q99.5, and q99.9. Alerts were available within 0.1 recorded seconds for 27/30, 27/30, and 24/30; within 5 seconds for 29/30, 28/30, and 27/30. Whole-bus density overlapped 28/30, 25/30, and 19/30; its corresponding 0.1-second counts were 3/30, 0/30, and 0/30, and 5-second counts were 26/30, 20/30, and 5/30.

Across five masquerade events, per-ID timing overlapped 4/5 at q99 and q99.5, and 1/5 at q99.9. Only 2/5 had an alert available within 5 seconds at q99/q99.5; 1/5 at q99.9. Whole-bus density overlapped 4/5, 3/5, and 1/5, with 5-second counts of 1/5, 0/5, and 0/5. These small, paired samples do not support broad family claims. Event times use the dataset's recorded clock and annotation intervals; they are not physical reaction-time validation.

`Multiple_attacks_2` keeps both duplicate interval occurrences and is reported as a capture union, not separate subattacks. Suspension uses interval-overlap diagnostics only and is excluded from attack-event recall summaries.

## Integrity, execution, and limits

- The corrected run accounted for all 48 frozen capture assignments and rechecked each current raw-file SHA-256 against the contract. All 48 prepared-cache hashes and frame counts matched. The 45 evaluation archives aligned to their row labels and window counts; 270 per-capture rows (45 captures × 2 rules × 3 cutoffs) had their confusion counts and rates independently recomputed from the saved score arrays. Population totals, all six calibration rows, frozen cutoffs, profile hashes, and the 106-file output checksum inventory matched.
- The frozen evaluation cutoff file was written before any evaluation score archive. The evaluator passes only timestamp and CAN ID fields to the timing rule; the label sidecar is used afterward for reporting. This is a code-and-artifact audit, not an independent implementation review.
- The original launch completed parsing and produced all 48 caches, then stopped at calibration because the evaluator mutated its cutoff dictionary during iteration. That run is preserved as `runs/can/can-mirgu-timing-v1-20260930`. The defect was fixed, the partial run was retained, its source and cache hashes were verified, and a fresh corrected output was completed at `runs/can/can-mirgu-timing-v1-20260930-fixed1` using those verified caches.
- `run_manifest.json` records completion and the final launcher log contains a completed summary, but the detached process launcher did not capture an integer operating-system exit code. Do not report a verified exit code of zero.
- The source HEAD was `6431985eb43f03727ae0ca7bfe8df2c85b8c4693`; the repository had substantial pre-existing uncommitted changes. Relevant evaluator/dependency, input, profile, threshold, summary, and output hashes are recorded in the run artifacts. No commit or push was made.
- Recorded wall-clock phase times in the corrected run were 35.61 seconds for rehashing/reusing prepared data, 30.61 seconds for fit and calibration, and 215.94 seconds for offline scoring. The first attempt spent 843.93 seconds parsing and preparing all 48 captures. These are batch-phase timings on this machine; hardware metrics were not recorded. They are not model-forward, per-frame, live, or end-to-end latency.
- No model training or random seeds were used; between-seed variation is not applicable. The positive labels are dataset annotations, not independently verified ground truth. The source is one anonymized vehicle, public and previously inspected; road-versus-proving-ground context may confound the score. Session independence is unverified, and the separately supplied Drive copy's terms and byte identity to the UCI deposit remain unresolved.
- The pre-run protocol called for fixture-based implementation acceptance checks. Those fixtures were not run before scoring. The post-run audit independently checked saved score/label alignment, metric arithmetic, hashes, and output completeness, but cannot retroactively satisfy that pre-run gate. Treat these results as exploratory, not a protocol-qualified validation.

## Research decision

This comparison does not justify another threshold sweep on the exposed files. The per-ID rule shows a real-attack timing signal in this source, while masquerade results are weak and clean false-alert behavior changes by day. The whole-bus comparator is quieter at its strictest cutoff but misses nearly all attack-labeled windows. Before adding model complexity, the next useful evidence is a new, independently documented recording set with clean and attack captures collected under comparable conditions. Keep its sessions and any related attack pairs grouped before freezing a new evaluation contract.

## Post-run reporting and acceptance review (2026-09-30)

The [implementation acceptance review](CAN_MIRGU_ACCEPTANCE_REVIEW.md) and [saved-output correction report](../runs/reports/can-mirgu-reporting-correction-20260930/summary.md) preserve the original run. All 270 capture, 24 population, and 24 clean-day headline rows matched; the recall, ordinary FPR, precision, scores, and thresholds above are unchanged. A coverage-reporting error made whole-bus density inherit per-ID eligibility. Corrected condition-specific coverage changes 135 evaluation count rows and 121 conditional FPR rows, with a maximum conditional change of 0.0216731 percentage points. Calibration whole-bus coverage changes from 306,463 to 306,481; its always-positive control precision is corrected from null to zero.

Constant controls now expose why episode counts need occupied time beside them: the always-positive clean control has only 1.3838 merged episodes/hour but occupies 100% of supported time. Original calibration scores/supports and within-window frame attribution were not retained, so their missing historical measures remain unavailable. Annotation time-support and sampled-row interval context agree on all saved attack windows. This correction did not reconstruct original event metrics.

All 59 synthetic acceptance checks and 11 reporting-audit fixtures passed after the study. The revised evaluator requires this gate before future data access, binds tested source/config bytes to execution, retains additional calibration/coverage/trigger evidence, and verifies recovery and final artifact integrity. These post-run checks do not retroactively satisfy the historical gate or establish detection effectiveness. No real captures were rescored in this pass.

## Reproduction and artifacts

Use a new, empty output directory when rerunning from the acquired files:

```powershell
.\.venv-road-gpu\Scripts\python.exe -B scripts\evaluate_can_mirgu_timing.py --out runs\can\can-mirgu-timing-v1-reproduction-01
```

The current evaluator contains the post-run safeguards and reporting changes. A fresh run would retain the original detector/threshold contract but produce an expanded output schema; it is not a byte-for-byte reproduction of the preserved artifacts. The old implementation is retained in the frozen source record linked from the acceptance review. Do not resume the historical run under changed code.

The run's detailed local artifacts are in [`runs/can/can-mirgu-timing-v1-20260930-fixed1`](../runs/can/can-mirgu-timing-v1-20260930-fixed1/summary.md): capture/day/population tables, event analysis, calibration details, frozen profiles and thresholds, per-capture score archives, manifest, and checksums. Raw captures and run outputs remain local and ignored by Git.
