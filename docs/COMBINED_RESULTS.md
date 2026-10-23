# Combined ID-and-timing GRU results

The combined-feature GRU completed seeds 42, 43, and 44 on the prepared Car Hacking split. It uses a categorical CAN-ID embedding and prediction objective together with bus and per-ID timing features. These repeated fits share one capture split and are not independent drives. Each run used 30 epochs, batch size 256, learning rate 0.001, two CPU threads, and a 148,519-parameter model.

## Measured results

| Attack family | Mean attack-window recall | Seed range |
| --- | ---: | ---: |
| DoS | 51.46% | 50.36–53.02% |
| Fuzzy | 99.97% | 99.97–99.97% |
| Gear | 3.68% | 3.64–3.71% |
| RPM | 2.55% | 2.52–2.58% |

Mean aggregate attack-window recall was 31.15% (30.97–31.41%). Aggregate test FPR averaged 2.90% (2.80–2.96%); normal-holdout FPR averaged 0.62% (0.53–0.68%). The seeds produced 30, 23, and 30 false-alert episodes over the same 101.289655 seconds of benign test exposure.

Each seed detected 1,194 of 1,200 labeled attack episodes (99.5%). This is an episode-level measure: one qualifying flagged window can count an episode as detected. It does not mean that most attack windows were detected. Gear and RPM window recall remained below 4%. For detected episodes only, within-seed median capture-time delay ranged from 21.88 to 22.07 ms, while p95 ranged from 1.74 to 1.75 seconds. Undetected episodes have no delay value.

Batch-one model-forward median latency ranged from 10.61 to 10.98 ms, and p95 from 13.13 to 13.93 ms. These CPU measurements exclude acquisition, parsing, feature construction, buffering, and alert delivery; they are not end-to-end latency guarantees.

## Interpretation

The combined configuration averaged 51.46% DoS window recall, compared with 25.52% for timing-only, while Fuzzy recall remained near 100%. It did not resolve the Gear and RPM blind spots. Mean aggregate recall was 31.15%, below the ID-only configuration's 94.42%; aggregate test FPR was 2.90%, below ID-only's 4.09%. These are configuration-level outcomes on one fixed split, not evidence that one feature caused a change or that the combined model is broadly effective.

The configurations use different representations, loss terms, model dimensions, and score averaging. The frozen threshold is set independently for each seed from benign calibration windows, with no tuning against attack test labels. Interpret the separate FPR populations and the short false-alert exposure as described in the [protocol](CAN_PROTOCOL.md).

## Provenance

- Per-seed runs: runs/can/gru-feature-comparison-20260923/results/car_hacking/combined/seed-{42,43,44}/.
- Three-seed summary: runs/can/gru-feature-comparison-20260923/results/summaries/combined/.
- Study ledger: runs/can/gru-feature-comparison-20260923/results/study.json.
- The frozen-source launcher completed with child exit code 0. Its manifest records copy_verified and snapshot_unchanged as true.

The fixed five-model comparison is complete. ROAD label verification and a separate evaluation, longer independent benign drives, and monitor fault/overload evidence remain necessary before making generalization or operational claims.