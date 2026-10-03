# ROAD timing diagnosis

Verified 2026-09-29. This is a post hoc diagnosis on already inspected ROAD captures. It uses the original saved profile and cutoff without changing detector behavior.

## Finding

The global cutoff in the first per-ID timing pilot is dominated by the dataset's filler identifier. None of the labeled target frames crossed that cutoff. The original injection captures nevertheless have shorter target-message intervals than their derived masquerade counterparts. The failed fixed operating point does not establish an absence of timing evidence.

The source semantics were missed in the initial timing implementation. ROAD's authors describe `0xFFF` as filler combining multiple original message IDs, while other anonymized IDs retain a one-to-one mapping. They also state timestamp accuracy of 100 microseconds. Numeric ID order does not preserve arbitration priority. [ROAD paper, sections 4.2 and 4.3](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0296879).

## Measured evidence

| Check using unchanged v1 settings | Result |
| --- | ---: |
| Benign calibration windows | 62,387 |
| Frozen q99 cutoff, reproduced exactly | 0.9998425475801531 |
| Windows exactly at the cutoff | 9,500 |
| Windows strictly above it | 241 |
| At-or-above-cutoff maxima belonging to filler ID 4095 | 9,739 of 9,741 |
| Remaining at-or-above-cutoff maxima | 2, ID 705 |
| Strictly above-cutoff maxima belonging to filler | 239 of 241 |
| Specific-target captures inspected | 26, comprising 13 related pairs |
| Metadata-positive target frames | 61,458 |
| Those frames crossing the cutoff | 0 |
| Any target-ID arrival crossing anywhere in those captures | 0 |
| Original captures with lower median positive-frame gap than paired masquerade | 13 of 13 |

The three fuzzing files have no specific target ID and are excluded from the 61,458-frame attribution denominator. All 32 test captures were rescored with the existing baseline; their window counts, positive counts, total alerts, and true-positive windows matched the original report. This is a reproducibility check on the same evidence, not an independent evaluation.

The score is `max(0, 1 - observed_interval / training_median)`. The frozen cutoff permits intervals below 1.574823 microseconds for ID 208, 1.575311 microseconds for ID 1760, and 15.744927 microseconds for ID 1255. All are below the stated source accuracy. For example, original `max_speedometer_attack_1` has a median labeled-frame gap of about 2,022 microseconds versus 9,999 in its derived counterpart. That recorded contrast is far from crossing the v1 cutoff.

At the time of this diagnosis, the ownership counts established that filler dominated v1 but had not tested exclusion. The completed [v2 comparison](ROAD_TIMING_V2_RESULTS.md) later quantified the effect: excluding 0xFFF shifts ownership to ordinary ID 778, yet leaves attack-window recall weak. Do not remove other IDs simply because they produced false alerts.

## Timestamp representation

The raw source samples confirm equal timestamps on some consecutive filler rows. They also show that a written 1-microsecond increment can become approximately 0.953674, 1.072884, or 1.192093 microseconds after subtracting large float64 timestamps, depending on the clock origin. The observed v1 cutoff coincides with the score for a 0.953674-microsecond filler interval.

This identifies a representation sensitivity near the calibration boundary. Exact decimal/integer arithmetic can preserve the written intervals, but cannot recover missing measurement accuracy. The tiny target decision boundaries remain a measurement limitation even after an arithmetic correction. No physical explanation for ID 961's short intervals has been established.

## Event-delay reporting correction completed

The historical evaluator computed each hit-window end minus the first positive timestamp inside that window. That could understate the elapsed time since event onset. The v2 evaluator now computes the earliest hit-window end minus the first positive-frame timestamp across the whole annotated event. A miss remains in the event denominator with a null delay.

The corrected values are saved in the [v2 results](ROAD_TIMING_V2_RESULTS.md) and its events.csv. The regression fixture proves the result differs from local-window delay when the first alert occurs well after the event begins. Historical reports remain unchanged and their earlier delay values should not be presented as event-onset delay or end-to-end latency.

## Reproducibility and limits

The [diagnostic report folder](../runs/reports/road-timing-mechanism-audit-20260929/summary.json) contains `audit.py`, `verify_diagnostic.py`, `verify_sources.py`, the scope recorded before frame analysis, per-ID calibration ownership, per-target interval/score distributions, raw timestamp examples, and verification records. The report keeps the previous experiment intact.

Prepared calibration/test inputs matched the prior report hashes. All 28 sampled raw source files matched preparation metadata hashes, and all 36 raw timestamp/ID examples matched their stored intervals. The 32 test capture count/decision checks and the calibration cutoff reproduction passed. These are analysis consistency checks; no new software test suite or neural experiment ran in this diagnostic pass.

Source HEAD: 6431985eb43f03727ae0ca7bfe8df2c85b8c4693. The working tree contains previous uncommitted work and the current uncommitted timing implementation. File hashes identify what was read. Independent reviewers examined dataset semantics and score/reporting logic; their findings were checked against source documentation and local artifacts.

The result is exploratory offline recorded CAN from one previously inspected vehicle dataset. The 13 pairs and overlapping windows are related observations. It establishes neither vehicle safety, real-time performance, CARLA validation, nor cross-vehicle generalization. See the [completed v2 comparison](ROAD_TIMING_V2_RESULTS.md) and its [implementation record](ROAD_TIMING_V2_PLAN.md).
