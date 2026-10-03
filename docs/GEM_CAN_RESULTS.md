# GEM-CAN v3 comparison results

Captured and verified on September 24, 2026. This is an offline CAN anomaly-detection study. It is not a CARLA experiment, a live-bus test, or vehicle-safety validation.

## Run record

- Source dataset: [GEM-CAN v3 record](https://zenodo.org/records/19161139) and [Data in Brief article](https://doi.org/10.1016/j.dib.2026.112805). Import decisions and source discrepancies are documented in [GEM-CAN import notes](GEM_CAN_IMPORT.md).
- Study output: `runs/can/gem-can-v3-comparison-20260924/` (local, ignored by Git).
- Source repository revision: `6431985eb43f03727ae0ca7bfe8df2c85b8c4693`. The worktree had uncommitted changes. Each run records the hashes of the four CAN source files, their combined source hash, the protocol, and prepared data artifacts so the run inputs can be checked against the working tree.
- Study configuration: five variants (`dense`, `sequence`, `id`, `timing`, `combined`), seeds 42, 43, and 44, 30 epochs per run, batch size 256, learning rate 0.001, two CPU threads, and the NVIDIA GeForce GTX 1660 Ti for model training/scoring.
- Launcher exit code: 0. All 15 child runs completed, each stored 30 training-loss entries and its model, calibration scores, test scores, and metrics. All five variant summaries completed and their JSON, CSV, and Markdown files are present.
- The family-analysis script verified all 15 score arrays against the prepared test windows and frame labels, checked the attack sidecar's 43,444 rows and SHA-256, checked saved predictions against frozen thresholds, and recomputed each threshold from benign calibration scores. No incomplete run or missing summary artifact was found.

## Data and protocol

The prepared dataset contains 100,000 normal frames and one separate 43,444-frame mixed attack trace. The normal capture is split chronologically into 60,000 fit frames, 20,000 calibration frames, and 20,000 holdout frames. Windows contain 64 frames and advance by 32 frames. The attack trace is test-only. This produces 624 calibration windows, 624 normal-holdout windows, and 1,356 attack-trace windows, for 1,980 test windows per run.

The model threshold is frozen at the 99th percentile of benign calibration scores using the project's `higher` quantile rule. Every variant flags 6 of 624 calibration windows (0.96%). Test windows are scored only after calibration. Precision, recall, F1, and pooled test FPR below are the mean of the three seed-level metrics; the `±` value is the sample standard deviation across three seeds, in percentage points. Neighboring windows overlap and are correlated.

## Results

| Variant | Precision % | Recall % | F1 % | Pooled test FPR % | Normal-holdout FPR % |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense | 95.55 ± 0.51 | 96.44 ± 0.00 | 95.99 ± 0.26 | 9.61 ± 1.15 | 8.60 ± 1.16 |
| Sequence | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 3.70 ± 0.48 | 2.83 ± 0.24 |
| ID | 71.66 ± 25.69 | 34.67 ± 53.52 | 37.05 ± 51.98 | 5.12 ± 0.48 | 4.06 ± 0.49 |
| Timing | 6.25 ± 0.00 | 0.15 ± 0.00 | 0.29 ± 0.00 | 4.75 ± 0.00 | 3.69 ± 0.00 |
| Combined | 97.67 ± 0.07 | 96.44 ± 0.00 | 97.05 ± 0.04 | 4.91 ± 0.16 | 3.85 ± 0.16 |

The pooled test denominator has 1,349 positive and 631 negative windows: 624 negative windows from the normal-capture holdout and only 7 normal-only windows in the attack trace. Every model flags all 7 of those 7 attack-trace normal windows except the sequence model, whose three runs flag 6, 4, and 7. Thus its mean attack-trace normal-window FPR is 80.95%; all other neural variants are at 100%. This is a tiny, attack-context-specific population, not a stable false-alarm estimate.

The 0.96% calibration FPR is the selected calibration operating point. The combined model's normal-holdout FPR is 3.85%, and it flags 7/7 normal-only windows in the attack trace. These results do not establish a sub-1% held-out false-alarm rate.

### Attack-family overlap changes the conclusion

The attack trace's 1,356 windows break down as follows:

- 1,229 DoS-only windows.
- 72 windows with DoS, brake tampering, and steering tampering together.
- 48 windows with brake and steering tampering together, but no DoS.
- 7 normal-only windows.

Each tampering family appears in 120 windows: 72 with DoS plus 48 without DoS. Brake and steering never occur separately from one another in the trace. Every neural variant and both simple rules detect **0 of the 48** tampering windows without DoS. The headline 60% brake and steering recall from the dense and combined models comes from detecting the 72 windows that also contain DoS. It is not evidence that either model detects isolated brake or steering tampering.

The combined model has the best aggregate metrics among the neural variants and is consistent across seeds: all three runs detect 1,301/1,349 positive windows, with 30–32 false positives out of 631 test-negative windows. It detects all 1,301 windows containing DoS and misses all 48 windows without DoS. Dense has the same recall but more false positives. The ID model varies sharply by seed: its true positives are 72, 30, and 1,301. The sequence and timing variants do not detect the attack patterns well at the frozen threshold.

### Simple rules are strong comparators

| Rule | Precision % | Recall % | Pooled test FPR % | Normal-holdout FPR % | DoS recall % | Tampering without DoS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Any unseen CAN ID in a window | 100.00 | 96.44 | 0.00 | 0.00 | 100.00 | 0/48 |
| Bus rate above 304.66 frames/s | 98.93 | 96.29 | 2.22 | 2.24 | 99.85 | 0/48 |

The bus-rate threshold is the 99th percentile of benign calibration windows, computed from the 63 inter-frame intervals in each 64-frame window. The unseen-ID rule's apparent success is explained by this dataset: the DoS uses an ID absent from the normal fit vocabulary. It is a useful shortcut baseline, not evidence of general attack detection. The bus-rate rule is also competitive for the DoS-heavy test mix. Neither rule detects any tampering window without DoS.

### Scoring time

The runner measured only a batch-one model forward pass on the GTX 1660 Ti. The mean across seed-level medians / mean across seed-level p95 measurements were: dense 1.59 / 1.89 ms; sequence 2.20 / 3.30 ms; ID 3.59 / 4.30 ms; timing 2.14 / 2.97 ms; combined 3.19 / 4.14 ms. These measurements exclude CAN capture, parsing, window buffering, threshold handling, and alert delivery, so they are not end-to-end IDS latency.

## Assessment and next evidence

The useful finding is that the current benchmark can make a detector look like it catches brake and steering attacks when its positive predictions are explained by the overlapping DoS traffic. This is a dataset-design limitation exposed by the evaluation, not a detector success. The combined model is the strongest neural result for this one test mix, but neither it nor the simple rules demonstrate sensitivity to brake or steering tampering independently.

The next research step should be an evaluation with separately recorded, labeled scenarios for normal operation, DoS, brake tampering, and steering tampering, plus additional independent normal drives. Keep capture/session boundaries intact between fit, calibration, and test; freeze thresholds before opening test results; report per-event as well as per-window outcomes. First verify the setup distinguishes each attack from benign traffic without relying on CAN-ID novelty or attack prevalence. Only then is another model-comparison run likely to answer a useful question.

### Follow-up dataset check

- The project already has a separate [AutoHack C-CAN evaluation](../runs/can/autohack-c-can-window-mask-v1-20260924/autohack-family-results/summary.md). AutoHack uses independent driving sessions and says attacks were labeled after their vehicle effects were observed. Its `Spoofing` class is still broader than brake- or steering-only tampering; the completed models' spoofing window recall is only 3.61–6.21% across variants. The official dataset describes physical responses including RPM fluctuation, EPB warnings, and PAS logic errors, but its class labels do not isolate those outcomes by actuator. [Official AutoHack dataset description](https://mose.kookmin.ac.kr/mose/AutoHackDataset.do)
- [CICIoV2024](https://www.unb.ca/cic/datasets/iov-dataset-2024.html) offers a separate `spoofing-STEERING_WHEEL` category on a 2019 Ford with operational ECUs, but the vehicle was kept immobile. Its official feature list does not show per-frame timestamps, so confirm the raw file format before using it with this project's timing features. The linked download currently opens a form requesting personal and organization details; no form was submitted.
- [ROAD](https://zenodo.org/records/10462796) has real, physically checked attacks such as false wheel-speed and speedometer signals, but the published scenarios do not provide the isolated brake/steering injections needed to close the GEM-CAN gap.

I did not find an openly downloadable dataset that combines separate brake-only and steering-only attack captures, independent normal drives, and physical outcome labels. CICIoV2024 could support a limited steering-message experiment if its files are obtained and their time fields are confirmed. A CARLA-linked synthetic CAN protocol could support controlled simulated brake/steering scenarios, but those results would describe that simulator-defined protocol only.

Important limits: the study uses one GEM e6 vehicle, the C-CAN dataset and one normal recording plus one mixed attack recording; it retrains on GEM normal data and therefore does not test zero-shot transfer from the prior dataset. Labels are source-provided CAN patterns. It does not show that a monitor blocked an attack or prevented a physical effect. CARLA is not part of this benchmark.

## Saved evidence

- Machine-readable measurements and per-seed counts: `runs/can/gem-can-v3-comparison-20260924/gem-can-family-results/results.json`.
- Reviewable summary: `runs/can/gem-can-v3-comparison-20260924/gem-can-family-results/summary.md`.
- Launcher record: `runs/can/gem-can-v3-comparison-20260924/launcher.json`.
- Study inventory: `runs/can/gem-can-v3-comparison-20260924/study.json`.
- Import procedure and source inconsistencies: [GEM-CAN import notes](GEM_CAN_IMPORT.md).
