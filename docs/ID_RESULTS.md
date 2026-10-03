# ID-only GRU results

The ID-only GRU configuration completed seeds 42, 43, and 44 on the prepared Car Hacking split. These repeated fits do not represent independent drives. The [protocol](CAN_PROTOCOL.md) describes the fixed split, benign calibration rule, and metric populations.

## Measured results

| Measure | Three-seed mean | Seed range |
| --- | ---: | ---: |
| DoS attack-window recall | 99.51% | 99.49–99.54% |
| Fuzzy attack-window recall | 99.69% | 99.68–99.70% |
| Gear attack-window recall | 82.49% | 74.74–89.00% |
| RPM attack-window recall | 99.35% | 99.33–99.40% |
| Aggregate attack-window recall | 94.42% | 92.09–96.36% |
| Aggregate test FPR | 4.09% | 3.97–4.27% |
| Normal-holdout FPR | 0.85% | 0.71–1.04% |

Each seed detected all 1,200 labeled attack episodes. The runs produced 38, 39, and 48 false-alert episodes over the same 101.289655 seconds of benign test exposure. Aggregate FPR includes negative-labeled windows inside attack captures; normal-holdout FPR uses only benign-role test captures. These values have different denominators and should remain separate.

The median capture-time detection delay ranged from 11.02 to 11.82 ms among detected episodes. Batch-one model-forward medians ranged from 8.53 to 15.23 ms, with p95 from 10.12 to 17.83 ms. Forward-pass timing excludes acquisition, parsing, feature construction, buffering, and alert delivery. It is not an end-to-end latency measure.

The higher attack recall comes with frequent false alerts in this short benign exposure. The 99th-percentile benign calibration target does not guarantee the same test FPR. This result does not establish a useful operating point or independent-drive behavior.

## What this configuration changes

The model receives the eight payload bytes and DLC as continuous features, plus a learned 16-dimensional embedding of the training vocabulary code. Its anomaly score combines continuous reconstruction MSE with `0.2 ×` categorical CAN-ID cross-entropy. Compared with `sequence`, it changes ID representation, adds an ID prediction head and parameters, and changes the loss objective. It is therefore a configuration comparison, not evidence that the embedding alone caused the recall increase.

An unseen ID maps to vocabulary code zero. Detection may partly reflect training-vocabulary novelty; the current results do not isolate that mechanism. An ID match is also not authenticated ECU identity.

## Provenance and remaining work

- Per-seed files: `runs/can/gru-feature-comparison-20260923/results/car_hacking/id/seed-{42,43,44}/`.
- Three-seed summary: `runs/can/gru-feature-comparison-20260923/results/summaries/id/`.
- Study ledger: `runs/can/gru-feature-comparison-20260923/results/study.json`.
- The source-snapshot launcher verified the copied implementation before execution. The completed feature-comparison launcher records child exit code 0 and snapshot_unchanged: true.

The timing and combined configurations are complete; see [timing results](TIMING_RESULTS.md) and [combined results](COMBINED_RESULTS.md). All variants share this capture split, so fresh independent captures and a separately prepared ROAD study are still required before making generalization claims.
