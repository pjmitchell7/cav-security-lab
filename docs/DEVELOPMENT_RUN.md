# Local Car Hacking development run

I ran the dense reconstruction model on the verified Car Hacking captures to check the data, training, and reporting path. This is a development run: one seed, ten epochs, and no model selection or independent replication. I kept its weights and detailed results under `runs/dev/can10/car_hacking/dense/seed-42/`, outside Git.

| Setting | Value |
| --- | --- |
| Seed | 42 |
| Device | Laptop CPU, two training threads |
| Window / hop | 64 / 32 frames |
| Threshold | 99th percentile of benign calibration windows, 1.0148 |
| Benign calibration false-positive rate | 0.99% |
| Benign holdout false-positive rate | 0.37% |

Recall over labeled windows was 98.9% for Fuzzy, 41.0% for RPM, approximately 0.01% for Gear, and 0% for DoS. The model therefore does not yet provide a useful detector across attack families. Its forward-pass latency excludes data preparation and any deployment overhead.

The next analysis should examine why DoS and Gear scores overlap benign scores, review label and timing behavior within each capture, and compare the planned sequence, ID, timing, and combined models under the same split. I need repeated seeds and a separate ROAD preparation before interpreting differences between configurations. The CARLA guidance policy is a separate experiment; this CAN model is not connected to simulated cars.

## Subsequent work

The [30-epoch dense baseline](BASELINE_30_EPOCH.md), [sequence GRU configuration](SEQUENCE_FIRST_RUN.md), and [ID-only GRU configuration](ID_RESULTS.md) are complete for seeds 42, 43, and 44. Sequence has major DoS and Gear gaps; ID-only has higher recall alongside a larger false-alert burden. This page preserves the earlier ten-epoch development result; it is not part of those three-seed summaries. The timing and combined GRU configurations are complete for three seeds each; see [timing results](TIMING_RESULTS.md) and [combined results](COMBINED_RESULTS.md). Independent ROAD work and longer benign drives remain.
