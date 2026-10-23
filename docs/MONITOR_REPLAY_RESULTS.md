# Recorded-frame monitor replay results

A passive replay completed on September 23, 2026, using the saved dense seed-42 model. It processed **997,775 recorded frames across five captures**, produced **31,175 finite window scores**, and took **79.287 seconds** including input checks and event writing. This exercised the local bundle, inference adapter, and [monitor boundary](CAN_MONITOR.md). It did not exercise a real CAN bus, vehicle controller, or a complete fault-testing program.

The [machine-readable result](results/monitor-replay-20260923.json) retains the exact settings, input hashes, confusion counts, coverage, and timing observations. The [replay workflow](CAN_REPLAY.md) explains the software boundary. This experiment is separate from the [complete three-seed dense baseline](BASELINE_30_EPOCH.md) and does not replace its evaluation populations.

## Recorded method

| Setting | Value |
| --- | --- |
| Model | Dense autoencoder from the completed 30-epoch seed-42 run; CPU, two threads |
| Decision | Unchanged threshold `0.9944676160812378`; `score > threshold` |
| Windows | 64 frames, hop 32; fresh monitor history for each capture |
| Selection | First 200,000 frames of each test segment, or its entire segment if shorter; no label-based selection |
| Inputs | Prepared inputs checked against training-time hashes; timing reconstructed from accepted frames |
| Labels | Attached to evidence after scoring; absent from monitor and model input |
| Bench policy | Recorded gap limit 1 s; observer freshness limit 250 ms; scorer callback budget 50 ms; at most 4,096 ID histories |
| Observer clock | `perf_counter`, Windows `QueryPerformanceCounter()`, reported resolution `1e-7` seconds; monotonic |

The model performed inference on replayed frames; this was not playback of cached scores. Frames were consumed as fast as the local process allowed, without real-time pacing. The bench policy values are explicit experiment settings, not justified vehicle safety limits. The recorded clock resolution is not a guarantee of timing accuracy or scheduling behavior.

## Detection and coverage

| Capture | Frames | Source span (s) | Windows | Model TP / positive windows | Model FP / negative windows | Windows with unknown IDs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Normal | 197,775 | 101.290 | 6,179 | 0 / 0 | 27 / 6,179 | 0 |
| DoS | 200,000 | 152.478 | 6,249 | 0 / 2,850 | 0 / 3,399 | 2,850 |
| Fuzzy | 200,000 | 180.091 | 6,249 | 2,465 / 2,492 | 17 / 3,757 | 2,492 |
| Gear | 200,000 | 96.936 | 6,249 | 2 / 3,640 | 1 / 2,609 | 0 |
| RPM | 200,000 | 97.289 | 6,249 | 1,887 / 3,655 | 0 / 2,594 | 0 |

Only Normal includes the full test segment; attack rows are prefixes of larger captures. These are one model's descriptive replay counts, not full attack-family metrics or additional independent drives. Normal's 27 false-positive windows agree with the recorded seed-42 baseline count; that agreement alone is not score-by-score regression or feature-parity validation.

The model missed **all 2,850 DoS-positive windows** in this sample. They contained IDs outside the training vocabulary and received `degraded` monitor status while `model_alarm` remained false. This exposes a coverage gap; it must not be relabeled as successful model detection. An unknown ID indicates novelty, not demonstrated malice.

Gear contained only known IDs, yet the model missed **3,638 of 3,640 positive windows**. A familiar ID therefore did not establish safe traffic or useful detection. These results support completing the predeclared temporal, categorical-ID, and timing comparisons; they do not establish which change will improve detection.

Fuzzy produced 27 below-threshold windows with unknown-ID coverage and `degraded` status; above-threshold windows retained both their alarm and coverage evidence. Model scores, coverage warnings, and monitor health are separate channels. Counts in this table use finite model scores regardless of coverage status.

There were **15 frames outside every finite scored window**, all in Normal's incomplete tail. All other replayed frames occurred in at least one finite scored window. The frequent `warmup` events also include arrivals between scoring hops; they do not mean those frames never entered a later scored window. This observation measures replay window coverage, not upstream receive loss.

## Observed timing

The table reports scorer callback time, including feature construction, model execution, and score validation. Values are milliseconds and are calculated separately within each capture.

| Capture | Calls | Median | p95 | p99 | Maximum |
| --- | ---: | ---: | ---: | ---: | ---: |
| Normal | 6,179 | 0.7427 | 1.2848 | 1.5692 | 2.0190 |
| DoS | 6,249 | 0.7446 | 1.2841 | 1.5386 | 2.2290 |
| Fuzzy | 6,249 | 0.7564 | 1.4024 | 1.6246 | 2.1640 |
| Gear | 6,249 | 0.7235 | 1.3405 | 1.5684 | 2.2447 |
| RPM | 6,249 | 0.7193 | 1.2749 | 1.5113 | 2.4965 |

Per-ingress processing medians ranged from 0.0095 to 0.0097 ms; most ingress calls did not run the scorer. Per-capture processing p99 ranged from 0.8101 to 0.8444 ms; the maximum processing observation was 2.5439 ms. These are not pooled percentiles and the low ingress medians must not be presented as inference latency.

Both measures exclude hardware acquisition, input-row conversion, event serialization, and transport. They also do not include the elapsed source time required to assemble a window. Total replay wall time includes additional work and is a different quantity. Laptop scheduling and concurrent activity can affect all observations.

All callback durations in this replay were below the configured **50 ms** budget. The monitor checks lateness only after a callback returns; it cannot preempt a stalled scorer. This observation supplies neither a hard real-time guarantee nor a bound on future vehicle response time.

## Evidence limits and retained history

Invalid-input, scoring-error, deadline-miss, reset, source-gap, history-exhaustion, and stale-episode counters were zero in this replay. Those conditions were not exercised there, so zero counters do not validate their handling. A separate suite of nine deterministic unit tests now exercises selected malformed-input, backward-time, gap, history-capacity, staleness, scorer-fault, deadline, coverage, and recovery cases. Artifact corruption, overload, stalled-worker, concurrency, and live-bus tests remain unperformed. No acquisition queue, receive-loss measurement, or verified hardware isolation is present.

The earlier replay at `runs/replay/dense42-monitor-20260923/` is retained. Its coarse clock produced zero medians and approximately 15–16 ms steps; its short-operation latency distributions are unsuitable for performance claims. Its counts remain descriptive historical evidence. Timing observations above come only from `runs/replay/dense42-monitor-hires-20260923/`.

The successful run records bundle manifest SHA-256 `06dd644ea4c6aacc3817928060b8b80042f678861ad7379c7c644a2d13ff72d9`. Its local `status.json` reports completion, and `events.jsonl` retains window events and post-score labels. Artifact hashes establish agreement with their references, not author authenticity or independent validation. The next evidence requirements remain in [SECURITY_ENGINEERING.md](SECURITY_ENGINEERING.md).
