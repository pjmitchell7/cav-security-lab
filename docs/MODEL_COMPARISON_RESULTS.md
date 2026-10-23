# Five-model Car Hacking comparison

All five declared configurations completed three 30-epoch seeds on the same prepared Car Hacking split. Values below are means across the three seeds. Seed repetition measures fit variability on this split; it does not add independent drives.

## Attack-window recall

| Configuration | DoS | Fuzzy | Gear | RPM | Aggregate recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense | 0.03% | 99.06% | 0.06% | 59.10% | 39.48% |
| Sequence GRU | 0.01% | 99.24% | 0.31% | 50.03% | 36.63% |
| ID-only GRU | 99.51% | 99.69% | 82.49% | 99.35% | 94.42% |
| Timing GRU | 25.52% | 99.96% | 2.40% | 2.12% | 26.16% |
| Combined ID-and-timing GRU | 51.46% | 99.97% | 3.68% | 2.55% | 31.15% |

## False alerts and episode-level outcomes

| Configuration | Aggregate test FPR | Normal-holdout FPR | Forward median (ms) | False-alert episodes per seed | Attack episodes detected |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense | 0.04% | 0.41% | 0.38 | 21–23 | 53.86% |
| Sequence GRU | 0.24% | 0.58% | 8.54 | 31–35 | 58.86% |
| ID-only GRU | 4.09% | 0.85% | 10.95 | 38–48 | 100.00% |
| Timing GRU | 2.21% | 0.79% | 11.54 | 28–42 | 98.67% |
| Combined ID-and-timing GRU | 2.90% | 0.62% | 10.82 | 23–30 | 99.50% |

False-alert counts use the same 101.289655 seconds of benign test exposure per seed. The aggregate test FPR denominator includes all negative-labeled test windows, including windows from attack captures. Normal-holdout FPR uses only benign-role test captures; these percentages answer different questions. The short recording does not support a reliable long-drive false-alert rate.

Episode detection counts an episode when a flagged window contains an injected frame from that episode. An episode may span many windows, so high episode detection can coexist with very low attack-window recall. For example, timing and combined configurations detect nearly all labeled episodes but still miss almost all Gear and RPM attack windows.

## What the comparison says

The ID-only configuration has the highest attack-window recall across all four families, alongside the largest false-alert burden and highest aggregate test FPR. Timing improves DoS recall over the sequence configuration but leaves Gear and RPM near zero and raises false alerts. The combined configuration raises DoS recall further, but Gear and RPM remain near zero. Dense and sequence retain much lower aggregate test FPR while missing almost all DoS and Gear windows.

There is no single result here that establishes an acceptable operating point. The relative cost of misses and false alerts has not been derived from a vehicle-specific hazard analysis. Each configuration changes more than one modeling factor: ID variants change representation, capacity, and objective, and timing variants change input dimensions and reconstruction averaging. These results do not isolate a causal feature effect.

Forward medians are means across seeds from batch-one CPU model inference only. It excludes parsing, buffering, feature construction, and alert delivery. None of the results establishes performance on another vehicle, an independent drive, the ROAD dataset, a live CAN bus, or a deployed vehicle.

## Detailed results and provenance

- Dense baseline: BASELINE_30_EPOCH.md
- Sequence GRU: SEQUENCE_FIRST_RUN.md
- ID-only GRU: ID_RESULTS.md
- Timing GRU: TIMING_RESULTS.md
- Combined ID-and-timing GRU: COMBINED_RESULTS.md
- Metric definitions and frozen protocol: CAN_PROTOCOL.md

Machine-readable outputs remain under the ignored local runs directory. The ID, timing, and combined fits used the frozen-source launcher, which completed with exit code 0 and an unchanged source snapshot.