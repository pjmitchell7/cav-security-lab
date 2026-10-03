# Next CAN experiment: timing of individual message types

Decision recorded 2026-09-29. This document first fixed the exploratory experiment settings, then records the implementation and its evaluation. The ROAD test captures and earlier model results had already been inspected before the new baseline was evaluated. This is not a preregistered or fresh validation study.

## Decision and purpose

The next experiment will compare a simple timing rule for each CAN identifier with the existing timing GRU and two simple controls on the existing ROAD split. It needs public recordings already on this laptop and ordinary CPU processing. No new neural training or CARLA work is required for this milestone.

The intended user is a researcher reviewing a recorded, single-bus vehicle trace. An alert should identify the message type, the measured interval, and its benign reference. It is a lead for investigation, not confirmation that an ECU was compromised. Unfamiliar or poorly supported message types must be shown as coverage gaps.

The question is specific: **does checking a message type's own recurrence expose targeted frame injection that a whole-bus rate or mixed-window model misses, and where does that timing evidence disappear?** The ROAD authors describe fabricated messages arriving immediately after legitimate messages with the same ID; their derived masquerade versions remove the preceding legitimate frame. Those paired files provide a mechanism check, with the original and derived version treated as related cases. [ROAD paper, sections 4.1.2 and 6.1](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0296879).

This decision does not follow from an assumption that unfamiliar IDs cause the LOSO failures. That association remains unresolved. It also does not assume per-vehicle enrollment solves detection: the existing GEM results show that every evaluated model missed all 48 windows containing brake/steering tampering without DoS. See [GEM results](GEM_CAN_RESULTS.md).

## Fixed inputs

Reuse `examples/road_manifest.json`, `data/processed/road-capture-v1`, and the completed `runs/can/road-comparison-20260923/results` study. Verify the prepared arrays and vocabulary against the saved training configuration's artifact hashes before analysis.

| Population | Captures | Frames | Use |
| --- | ---: | ---: | --- |
| Benign training | 7 | 11,434,857 | Fit per-ID interval reference |
| Benign calibration | 2 | 1,996,476 | Set and freeze the window-score cutoff |
| Test | 32 | 13,984,650 | Three benign captures and 29 attack captures |

The 29 attack files comprise 13 fabrication/derived-masquerade pairs and three fuzzing files. Verify that inventory from the manifest. Retain the existing exclusion of four state-level accelerator scenarios lacking frame-level labeling metadata. Apply the manifest's inclusive time, ID, and payload labeling rule separately in each file; do not copy labels by row number between a pair. The documented two-row endpoint difference in `correlated_signal_attack_3` must remain visible. See [ROAD preparation](ROAD_DATASET.md).

Main neural reference: the already saved `timing` variant, seeds 42, 43, and 44. These three seeds share one split. The remaining completed neural variants may be linked as context but must not become a new winner-selection exercise.

## Baseline definition

1. Reconstruct the preceding occurrence of each numeric CAN ID within each capture. Clear that history at a capture boundary and immediately before a frame whose gap from the preceding bus frame is strictly greater than 1.0 second. Never fit or score an interval across either boundary. Track whether a preceding occurrence exists: the first observation after a reset is not a measured zero-length interval.
2. Fit each ID's reference interval as the median of its valid, nonnegative interarrival intervals in benign training captures only. Keep measured equal-timestamp repeats in the inventory. An ID needs at least 100 intervals and a finite, strictly positive median to be supported. The 100-interval floor is a declared research convention, not a confidence or safety guarantee.
3. For a supported arrival with a preceding observation, calculate `max(0, 1 - observed_interval / reference_interval)`. A normal or slower interval scores zero; a much shorter interval approaches one. Preserve the ID, observed interval, reference interval, and first-observation/timestamp-tie flags for explanation.
4. Score each existing 64-frame window, at the existing 32-frame hop, as the maximum eligible arrival score in that window. Preserve prior-ID history before the window start, subject to the resets above. If no arrival is eligible, return an unavailable score rather than zero. Report partial coverage separately and retain all IDs tied for the maximum. A gap-crossing window may have a finite score from its other eligible arrivals; retain that as model-only evidence and mark the window as degraded.
5. On the two benign calibration files, compute the 99th percentile of all finite window scores with NumPy's `higher` rule, including partially covered and gap-crossing windows. Scorable means at least one eligible arrival. Record the exact calibration count and its coverage breakdown. Persist the profile and cutoff before loading test scores or labels into the evaluator. A positive decision is strictly `score > threshold`.
6. Keep a saturated cutoff of one, an all-off outcome, or inadequate calibration support as explicit results. Do not change the score, quantile, minimum count, or selected IDs in response to test outcomes.

This is an arrival-based short-gap detector. It does not detect a missing message merely because no new frame arrives. It does not authenticate senders, decode physical signals, or establish that an observed payload is physically correct. No payload-change model is included in this first pilot.

The main score comparison preserves the existing prepared window identities. A source gap over the existing one-second replay bench setting resets only the baseline's preceding-ID history and is marked separately; windows crossing it are not described as healthy coverage. The same gap mask applies to all controls and saved neural results, retaining their finite scores as model-only evidence. This bookkeeping setting is not an operational CAN timing requirement. A later monitor integration that resets/rebuilds windows must be evaluated separately because its windows can differ from the frozen offline comparison.

## Controls and fair comparison

- Whole-bus-rate control: `63 / (last_timestamp - first_timestamp)` per 64-frame window, with its own benign-calibration q99, `higher`, strict-greater rule. Nonpositive or invalid spans are unavailable, not normal.
- ID-novelty control: a fixed flag if any window ID is absent from benign training. Report it as a novelty heuristic, keeping coverage and attack truth distinct.
- Saved timing GRU: use the original scores and original calibrated thresholds for all three seeds. Verify exact capture, label, window start/end alignment. Reusing a score is not re-running inference or measuring latency.

Each calibrated rule uses the same benign calibration files and nominal q99. Realized clean-test FPR can differ and must be measured. This compares complete detectors; it does not isolate one neural feature or prove the cause of any advantage.

## Evidence the implementation must produce

Report every clean test capture, every attack capture and family, and each fabrication/masquerade pair separately. Show positive and negative window counts, raw alert counts, attack-window recall, clean FPR, negative-context FPR inside attack captures, and score ranking with its population/prevalence. Keep capture-macro and pooled clean results separate.

Use the source injection intervals as annotated events. A hit requires a raw alert window containing a metadata-positive frame. The score becomes available at the window end; first-hit delay is measured from the first matched positive frame, with misses retained in the denominator. Store the alerting ID and whether it matches an annotated target as a descriptive check. An event hit is not proof that the alert was caused by the injected frame.

Count coverage using distinct frame/window identities. Separate fully covered, partially covered, first-observation, unsupported-ID, gap-crossing, and unscorable cases. For the new baseline, fully covered means every frame has an eligible interval and the window crosses no declared gap. For each comparator, state its own input-support criterion and apply the same gap mask. An unscored attack remains a missed detection in unconditional window recall; unconditional event recall includes every annotated event, including events with no scorable windows.

Model-only conditional FPR is false alerts divided by all finite-score benign windows, including partially covered windows; a partial below-threshold window contributes only a conditional model-negative decision, never a healthy-status decision. Also report FPR restricted to fully covered, non-gap benign windows, with its separate denominator. Conditional precision and recall use only finite-score rows; unconditional recall uses all labeled positives. Report raw TP/FP/TN/FN, unavailable positives and negatives, and coverage counts so missing support cannot improve the headline recall or masquerade as healthy negatives. Use null, not zero, for any metric with a zero denominator.

Report raw flagged-window interval unions, connected episode counts, and their union duration on benign captures. Split support at the declared source-gap boundaries and report excluded gap time plus total capture span. Observed exposure is the sum of consecutive nonnegative bus-frame intervals at most 1.0 second. The primary episodes/hour denominator is that exposure in hours, not the duration of alerts. Separately report the interval-union exposure of all complete windows, all finite-score windows, and fully covered windows, after removing gaps. Any secondary rate using one of those denominators must name it explicitly.

Call the flagged-union duration divided by the union duration of all complete windows **retrospective window-support occupancy**, since it uses the input window interval; it is not delivered-alarm duration. Also show flagged-union duration as a fraction of all observed exposure and report unwindowed prefix/tail time. Always show occupancy and window FPR alongside episodes/hour. An always-on alarm must show 100% window-support occupancy even if it produces one episode; an all-unscorable trace must show unavailable decisions and zero scorable exposure. No debounce, UI latch, or notification suppression may change these raw metrics.

The expected direction is stronger short-gap evidence in original fabrication cases than in their derived masquerade counterparts. That expectation can fail. A gain with increased clean false alerts is a measured tradeoff, not an unconditional improvement. A miss on cadence-preserving manipulation documents the timing detector's boundary. Numerical deployment alert budgets and response deadlines remain unspecified because no operational owner/use case has supplied them.


## Execution outcome (2026-09-29)

The fixed rule was implemented in cavlab/can_timing_baseline.py, evaluated by scripts/evaluate_road_per_id_timing.py, and tested in tests/test_can_timing_baseline.py and tests/test_road_per_id_timing_eval.py. See the [human-readable report](../runs/reports/road-per-id-timing-v1-20260929-final-v2/summary.md), [machine-readable summary](../runs/reports/road-per-id-timing-v1-20260929-final-v2/summary.json), and checksums.sha256.

The profile used seven benign training captures and supported 106 of 106 observed IDs. A cutoff of 0.9998425 was set from 62,387 finite benign calibration windows across two captures. On 32 test captures (13,984,650 frames; 436,971 overlapping windows), the rule had 0.28% unconditional positive-window recall, 0.33% pooled clean-test FPR, and 0.35% FPR on negative windows inside attack captures. Its permissive annotated-event hit count was 24/29, but in the 22 hit events with a specific target ID, the maximum-scoring alert ID matched none of the target IDs. In 13 related original/derived masquerade pairs, original recall was higher in zero pairs, lower in 11, and tied in two; the mean original-minus-masquerade difference was -0.00011. The expected mechanism was not supported.

The saved timing-GRU seeds 42/43/44 had 3.20–4.13% unconditional attack-window recall and 2.53–3.25% pooled clean-test FPR; their score arrays were reused, not retrained or rescored. The whole-bus-rate control had 0.37% attack recall and 0.32% clean-test FPR. The novelty rule had 1.01% recall and no clean alerts. Per-ID timing produced about 430 false-alert episodes per clean observed hour despite its low window FPR. These figures describe this one previously inspected vehicle dataset and fixed split, not a deployment target or generalization estimate.

The key caveat is that an event hit means only that some flagged window overlapped a frame labeled positive. It does not establish that the flagged CAN message caused the alert. This pilot does not establish sender identity, payload correctness, ability to detect missing messages, live hardware performance, CARLA integration, vehicle safety, or end-to-end latency. The next useful analysis is to inspect the target-ID frame scores and determine why unrelated IDs dominate the flagged windows, then choose a separate, genuinely uninspected capture set for replication before proposing another detector change.
## Implementation and completion checks

Add an isolated baseline/profile module, a new analysis entry point, focused tests, and a fresh report directory. Preserve earlier scripts, model checkpoints, prepared arrays, and reports. The score function must accept unlabeled frames; labels are attached only by the post-score evaluator.

Required meaningful checks include: first-seen ID versus a measured timestamp tie; interleaved IDs with unchanged per-ID cadence; a short same-ID gap; an unsupported ID; capture and source-gap resets; tied maximum scores; threshold equality; calibration saturation; partial-window calibration membership; overlapping-window alignment; and an always-positive/all-negative/unscorable reporting fixture with explicit exposure denominators. Require profile/calibration serialization agreement and input/output hashes. Do not run another neural study.

Completion means the comparisons, counts, coverage, provenance, and limits are correct even if the detector fails. Report the hypothesis outcome once, then choose a follow-up from the mechanism observed. Do not start a parameter sweep to rescue an unfavorable result.

## Data available for a later replication

| Candidate | What it can provide | What it cannot establish now |
| --- | --- | --- |
| Existing ROAD split | A cheap mechanism test with clean captures and related injection/masquerade cases | Fresh validation, independent sessions, or multiple vehicles; these data were already inspected |
| AutoHack P-CAN | A previously unscored bus; its official train/test are different driving sequences; local archive is available | Blind confirmation: P-CAN shares collection time with C-CAN, and the existing importer inspected other-bus labels/counts |
| Remaining DTU sets | More curated vehicle/attack combinations | Verified new drives; replay construction and repeated prefixes need lineage checks |
| CICIoV2024 | Explicit steering-spoofing category | Timing/session testing until raw time fields, access, reuse terms, and stationary-vehicle limits are resolved |

AutoHack P-CAN is a later exploratory replication candidate, not the immediate task. Its documented independent train/test sequences do not make its test session independent from the C-CAN test session already examined in this project. Sources: [official AutoHack description](https://mose.kookmin.ac.kr/mose/AutoHackDataset.do), [VehicleSec 2026 paper](https://www.usenix.org/system/files/vehiclesec26-song.pdf). DTU's data construction and mappings are described in the [creator record](https://figshare.com/articles/dataset/can-train-and-test/24805533) and [paper](https://backend.orbit.dtu.dk/ws/portalfiles/portal/354413940/1-s2.0-S0167404824000786-main.pdf). CICIoV conditions come from its [official catalog](https://www.unb.ca/cic/datasets/iov-dataset-2024.html). Metadata reviewed 2026-09-29; no external data were downloaded for this planning pass.

## Reproducibility record

Source repository HEAD at execution: 6431985eb43f03727ae0ca7bfe8df2c85b8c4693, with pre-existing user changes preserved. New implementation and documentation files remain uncommitted; the report identifies the exact evaluator, baseline module, prepared data, saved timing-GRU scores, and thresholds by hash. The final report and its checksums.sha256 verify all 12 outputs; all 61 recorded input hashes matched at completion. The original frozen ROAD study launcher and child both exited with code 0; its ledger recorded 15 of 15 completed runs and five completed summaries. The baseline tests (10) and evaluation-report edge-case tests (4) passed. No model training or CARLA run was performed.


## Follow-up diagnosis (2026-09-29)

The [completed fixed-score audit](ROAD_TIMING_DIAGNOSIS.md) found that filler traffic dominates calibration and that none of 61,458 metadata-positive target frames crosses the cutoff. Lower target gaps in all 13 original/derived pairs show that the earlier failed operating point does not establish absence of a recorded timing contrast. Source semantics, timestamp representation, and event-delay reporting now have a bounded [v2 implementation plan](ROAD_TIMING_V2_PLAN.md).
