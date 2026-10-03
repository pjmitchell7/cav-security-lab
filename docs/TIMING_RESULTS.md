# Timing-feature GRU results

The timing-feature GRU completed seeds 42, 43, and 44 on the prepared Car Hacking split. These repeated fits use the same captures and are not independent drives. See the [protocol](CAN_PROTOCOL.md) for feature construction, score definitions, and denominators.

## Measured results

| Attack family | Mean attack-window recall | Seed range |
| --- | ---: | ---: |
| DoS | 25.52% | 24.87–25.90% |
| Fuzzy | 99.96% | 99.96–99.96% |
| Gear | 2.40% | 2.30–2.57% |
| RPM | 2.12% | 2.10–2.14% |

Mean aggregate attack-window recall was 26.16% (26.03–26.27%). Aggregate test FPR averaged 2.21% (1.96–2.43%); normal-holdout FPR averaged 0.79% (0.65–0.87%). The three seeds recorded 41, 28, and 42 false-alert episodes over the same 101.289655 seconds of benign test exposure.

The model detected 1,181, 1,186, and 1,185 of 1,200 labeled attack episodes (98.67% mean). Episode detection is not the same measure as positive-window recall: Gear and RPM window recall remained near 2%. Among detected episodes only, the within-seed median capture-time delay ranged from 21.66 to 24.25 ms (mean of seed medians 22.56 ms); the within-seed p95 ranged from 1.94 to 2.02 s. Missed episodes have no delay value. Batch-one model-forward medians ranged from 10.39 to 13.22 ms and p95 from 13.27 to 17.67 ms; these exclude acquisition, parsing, feature construction, buffering, and alert delivery.

## Interpretation

Relative to the sequence GRU on this fixed split, timing features raised DoS window recall from 0.0107% to 25.52% and Fuzzy recall from 99.24% to 99.96%, but reduced Gear and RPM recall and aggregate recall (36.63% to 26.16%). Aggregate test FPR increased from 0.24% to 2.21%. The evidence therefore does not show an overall improvement.

This is a configuration comparison, not an isolated test of timing. Timing adds two standardized inputs and changes the number of reconstruction terms and their averaging. A timing signal can also encode capture conditions. Results from this split do not establish that timing generalizes to new drives.

## Provenance and remaining work

- Per-seed files: runs/can/gru-feature-comparison-20260923/results/car_hacking/timing/seed-{42,43,44}/.
- Three-seed summary: runs/can/gru-feature-comparison-20260923/results/summaries/timing/.
- Study ledger: runs/can/gru-feature-comparison-20260923/results/study.json.
- The frozen-source launcher verified its copied implementation before execution. The completed feature-comparison launcher records child exit code 0 and snapshot_unchanged: true.

The fixed comparison is complete; see the [combined results](COMBINED_RESULTS.md) and [five-model summary](MODEL_COMPARISON_RESULTS.md). All configurations reuse this capture split, so independent benign drives and a separately prepared ROAD evaluation are needed before making generalization claims.
