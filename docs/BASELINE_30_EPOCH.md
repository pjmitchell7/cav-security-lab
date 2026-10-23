# Thirty-epoch dense CAN baseline

I completed the dense reference model at 30 epochs with seeds 42, 43, and 44 on September 22, 2026, local time. Each run reached `completed` status. The strict repeated-seed summary accepted their matching data, source, protocol, and training configurations.

The main finding is consistent across the three seeds: Fuzzy window recall is high, RPM recall is partial, and almost all DoS and Gear attack windows remain undetected. This completed the dense reference portion of the planned comparison. As of this baseline record on September 22, 2026, the four GRU configurations and independent ROAD preparation and evaluation remained outstanding; see the [current project summary](../README.md) for later progress.

## Recorded setup

| Setting | Value |
| --- | --- |
| Model | Dense autoencoder; 185,376 parameters |
| Training | 30 epochs; seeds 42, 43, 44; final epoch retained |
| Optimizer | Adam; learning rate 0.001; weight decay 0.00001 |
| Batch size | 256 |
| Input | 64 frames, hop 32; payload, DLC, numeric ID code; no timing features |
| Split windows | 18,540 training; 6,179 calibration; 412,586 test |
| Test labels | 199,398 positive windows; 213,188 negative windows |
| Normal holdout | 6,179 windows from the benign-role test segment |
| Calibration | Benign 99th percentile, `method="higher"`; alert when `score > threshold` |
| Environment | Python 3.12.6; PyTorch 2.14.0+cpu; NumPy 2.5.3; Windows 11 |
| Compute | CPU, two threads; deterministic PyTorch algorithms requested |

The vocabulary and scaler use training frames only. Calibration was saved before attack evaluation. The full method, metric populations, and limitations are in [CAN_PROTOCOL.md](CAN_PROTOCOL.md).

## Measured results

### Attack-window recall

The last column reports mean percent recall ± sample standard deviation in **percentage points**, across three seeds on the same split. These are not confidence intervals or independent-drive estimates.

| Family | Positive windows per seed | Seed 42 | Seed 43 | Seed 44 | Mean ± sample SD |
| --- | ---: | ---: | ---: | ---: | ---: |
| DoS | 34,264 | 0.0263% | 0.0292% | 0.0350% | 0.0302% ± 0.0045 pp |
| Fuzzy | 40,641 | 99.0502% | 99.0650% | 99.0625% | 99.0592% ± 0.0079 pp |
| Gear | 59,496 | 0.0622% | 0.0588% | 0.0723% | 0.0644% ± 0.0070 pp |
| RPM | 64,997 | 58.7689% | 57.8919% | 60.6336% | 59.0981% ± 1.4002 pp |

Aggregate precision is 99.9044% ± 0.0022 pp, recall is 39.4785% ± 0.4592 pp, and F1 is 56.5924% ± 0.4712 pp. The high precision does not compensate for the large numbers of missed attack windows; the per-family results expose that weakness.

### Thresholds and false alerts

The calibration FPR is 0.9872% for every seed (61 of 6,179 calibration windows). Each seed has its own threshold under the same frozen calibration rule.

| Seed | Threshold | Normal holdout FP windows / 6,179 | Normal holdout FPR | All negative test FP windows / 213,188 | Recorded run elapsed |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42 | 0.9944676161 | 27 | 0.4370% | 77 | 170.03 s |
| 43 | 0.9920451045 | 24 | 0.3884% | 73 | 168.10 s |
| 44 | 0.9926536679 | 25 | 0.4046% | 76 | 169.39 s |

Mean normal holdout FPR is 0.4100% ± 0.0247 pp. Mean aggregate FPR is 0.0353% ± 0.0010 pp, measured over a larger population that includes negative-labeled windows inside attack captures. These are different denominators and should not be substituted for one another. Recorded elapsed time includes initialization, fitting, calibration, evaluation, and artifact production; the three runs total about 8 minutes 28 seconds.

False-alert episodes merge overlapping or touching flagged windows. Each seed observes the **same 101.289655 seconds** of benign test traffic, or 0.0281360153 hours:

| Seed | Observed false-alert episodes | Exposure | Extrapolated episodes/hour |
| --- | ---: | ---: | ---: |
| 42 | 23 | 101.289655 s | 817.46 |
| 43 | 21 | 101.289655 s | 746.37 |
| 44 | 22 | 101.289655 s | 781.92 |

The mean rate is 781.92 ± 35.54 episodes/hour across seeds. It extrapolates from a short recording; an additional observed episode changes the rate by about 35.54/hour. Repeating the same recording three times does not triple independent observation time. The observed counts and exposure are more informative than an hourly rate presented by itself.

### Attack episodes and timing

The protocol identifies 1,200 attack episodes per seed from injected-frame timestamps, splitting episodes when successive injections are more than one second apart. A qualifying alert must contain an injection timestamp from that episode within its window interval.

| Seed | Detected / total episodes | Missed episodes | Detection rate | Detected-only median delay | Detected-only delay p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42 | 642 / 1,200 | 558 | 53.5000% | 19.544 ms | 0.899490 s |
| 43 | 642 / 1,200 | 558 | 53.5000% | 19.400 ms | 0.899490 s |
| 44 | 655 / 1,200 | 545 | 54.5833% | 19.329 ms | 1.691294 s |

Mean episode detection rate is 53.8611% ± 0.6255 pp. The short median delay applies only to detected episodes; missed episodes have no delay value. It therefore cannot support a claim that attacks generally receive fast alerts. Delay is measured on the capture clock at window end and excludes processing and delivery overhead.

The across-seed mean of batch-one forward median latency is 0.3794 ± 0.0344 ms; the mean of forward p95 latency is 0.4378 ± 0.0398 ms. Each benchmark uses ten warm-ups and 100 timed calls on the first test window. It excludes parsing, feature construction, buffering, and alert delivery.

## Interpretation and next decisions

The dense model is not a useful detector across all four attack families at this operating point. DoS and Gear failure is present in all three 30-epoch runs. The result supports proceeding with the already specified GRU, categorical-ID, and timing comparisons while keeping held-out attack labels out of threshold selection and model tuning.

The saved-score analysis for seed 42 verifies all ten prepared artifacts against their training-time hashes and aligns all 412,586 score rows with capture, family, label, and exact window timestamps. DoS attack-score median/p99 are approximately 0.813625/0.929170, and Gear values are 0.824777/0.947761, below the unchanged 0.994468 threshold. Fuzzy attack-score median is 1.34421; RPM median is 1.00687. These describe score separation in one saved run; they do not establish which feature caused the error or guarantee that another configuration will improve it. See [CAN_DIAGNOSTICS.md](CAN_DIAGNOSTICS.md).

The ten-epoch development result is historical context, not a controlled epoch-selection experiment. I did not select the 30-epoch threshold using test labels. Capture conditions, overlapping windows, the short normal holdout, and the documented recording-tail decisions still constrain interpretation. Independent benign drives and a separate ROAD study are needed before making operational claims.

## Evidence and provenance

The compact [machine-readable measurement record](results/dense30-20260922.json) is version controlled with this document. It retains metric values and populations, configuration hashes, and per-seed execution metadata without local machine paths.

Detailed artifacts remain local, outside Git:

- Runs: `runs/can/baseline-20260922/car_hacking/dense/seed-{42,43,44}/`.
- Strict summary: `runs/analysis/dense30-three-seed-20260922/summary.json`, `metrics.csv`, and `summary.md`.
- Prepared-input-verified seed-42 diagnostics: `runs/analysis/dense30-seed42-verified-20260922/diagnostics.json` and `diagnostics.md`.
- Exact core source snapshot: `runs/can/baseline-20260922/source-snapshot/cavlab/`, with the accompanying snapshot manifest.
- Environment package list: `runs/can/baseline-20260922/environment.txt`. The run records the actual PyTorch build as `2.14.0+cpu`; the package-list version string is `2.14.0`.

| Identity | SHA-256 |
| --- | --- |
| Manifest | `cf80472fbd19c86c1c21dca16ba787d55b606e50568f74df49c738f36956bb80` |
| Prepared metadata | `55b29eebc0d4dc844438b5f9051e4ab2b2ca54290063b5f96213614b114be258` |
| Protocol | `24b05a7b2f7108630e3212534d81dcb0d0cd5d945ee24081b01b0aeb83f312de` |
| Combined core source | `2658f3d77302f98d556f84c15bcb083596c7269cb986cec6fa45a690d66b5033` |

Commit `9013ec7` records the baseline core implementation. The run configurations record the earlier checkout revision `d85a207` plus exact hashes of the then-uncommitted source. Git line-ending normalization can change raw file hashes, so the byte-preserving local snapshot is authoritative for matching those recorded source hashes. Later parser changes have a different source identity and must not silently be averaged into this baseline's repeated-seed summary.

Completion status and a strict summary establish execution/artifact consistency, not independent validation. The diagnostic additionally checks current prepared-input identity; it does not rerun model inference or rehash the original raw captures.
