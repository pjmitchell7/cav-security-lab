# CAN-MIRGU timing study v1

Protocol frozen 2026-09-30, before detector fitting or scoring on CAN-MIRGU. Status: implementation pending. This is a bounded exploratory study on a previously inspected source. It is not an independent-session validation or a deployment acceptance test.

The machine-readable contract is [can_mirgu_timing_v1.json](../examples/can_mirgu_timing_v1.json). Capture assignments and acquired-file hashes are authoritative there. The [design evidence](../data/manifests/can-mirgu-protocol-evidence-20260930.json) records checks derived from the completed intake reports, without another raw-data scan. Current source HEAD is 6431985eb43f03727ae0ca7bfe8df2c85b8c4693, with substantial pre-existing uncommitted work; file hashes identify the actual baseline and parser more precisely than HEAD alone.

## Question and reason

Can the existing short-interarrival detector, enrolled on benign recordings from this one vehicle, identify real injection evidence while remaining quiet on other benign recordings? The ROAD result was weak, so this is one bounded mechanism check on a different recorded source, not a claim that more timing optimization will solve CAN security. The main outputs are clean alert burden, supported attack evidence, and coverage gaps. A negative result is useful if it closes this candidate rather than starting another threshold search.

Use the existing interpretable timing rule, a simple whole-bus-rate comparator, and two constant controls. The rate comparator asks whether per-ID timing adds evidence beyond unusually dense traffic. No neural network, GPU training, seed sweep, payload model, runtime control integration, or automatic vehicle response belongs to this study. Payload and missing-message detection are separate possible mechanisms whose need may be exposed here.

## Source and split

The author-linked Drive copy is pinned separately from the malformed UCI download. The [creator paper, sections IV and V](https://www.ndss-symposium.org/wp-content/uploads/vehiclesec2024-43-paper.pdf) describes one vehicle, benign road recordings, proving-ground injection recordings, and derived masquerade/suspension files. These contexts can confound detection. This corpus cannot establish cross-vehicle generalization. See [intake evidence](CAN_MIRGU_INTAKE_RESULTS.md) for attribution, acquisition, unknown terms for the separate Drive copy, and annotation limitations. Keep raw traces and payload-bearing artifacts local and Git-ignored; do not infer redistribution rights from UCI's license.

| Partition / population | Whole source folders | Files | Frames | Complete 64/32 windows expected |
| --- | --- | ---: | ---: | ---: |
| Fit, benign | Day 2 | 2 | 20,204,091 | 631,375 |
| Calibration, benign | Day 3 | 1 | 9,807,445 | 306,481 |
| Evaluation, clean | Days 1, 4, 5, 6 | 9 | 76,467,886 | 2,389,611 |
| Evaluation, real injection | Real attacks | 26 | 14,990,199 | 468,405 |
| Evaluation, paired derivative | Masquerade attacks | 5 | 2,217,542 | 69,291 |
| Evaluation, absence diagnostic | Suspension attacks | 5 | 2,976,163 | 92,997 |

Window counts come from source frame counts, not scored outcomes. There is no random frame split, cross-file window, concatenated time history, or inferred session ID. These are folder-separated recordings, not verified independent sessions. Day 1 precedes fit/calibration in reported coordinates, so this is not a chronological future-only test.

**Why Day 1 is evaluation:** the five suspension ranges form a chain between Day 1 file 5 and file 6, with endpoint gaps of one or two millionths in the reported time coordinate. Treat all six Day 1 files and five suspension files as one provisional related group. This is evidence for conservative grouping, not proof of a specific parent. An exhaustive comparison of 1,128 saved capture-range pairs found only the five known real/masquerade intersections and ten nonoverlapping adjacencies within one reported unit. No such edge crosses the frozen partitions. Different ranges still cannot exclude internal reuse or independent clock origins.

The five real/masquerade pairs with matching normalized first/last 256 record bodies remain explicit pairs. Do not merge their outcomes into an independent replication count. Whole-file hashes and range checks are limited overlap evidence; the strict generic inventory checker remains unchanged and must not be marked confirmatory-ready with invented lineage.

## Input and timestamp contract

The importer must preserve file order, every accepted frame, ties, and the original row index. Parse CAN IDs as hexadecimal, preserve channel and payload/DLC for source verification, and enforce the pinned candump grammar and binary trailing token. The scorer receives only numeric ID and time. Store labels separately, row-aligned; filenames, folder names, metadata intervals, targets, labels, and absolute epoch are not detector features. Reject changed hashes, malformed rows, backsteps, channel/schema changes, or count mismatches rather than silently repairing them.

Store each six-decimal timestamp as an int64 tick using exact decimal parsing at 1,000,000 ticks per reported second. Range-check it and subtract the file origin before floating conversion. The paper identifies metadata durations in seconds. All 36 attack file spans agree with metadata elapsed_sec within 0.000613 reported seconds: 32 exactly, three differ by +0.000001, and Multiple_attacks_2 differs by -0.000613. This supports using the source's seconds scale; it does not establish UTC epoch correctness, synchronized clocks, or microsecond physical accuracy. Report hours and delay as recorded-time measures.

The existing baseline converts relative ticks to float64 seconds before computing intervals. Preserve that behavior for this comparison and record it explicitly; do not call its score arithmetic exact integer differencing. Integer ticks remain authoritative for source checks, interval membership, and row alignment. Any implementation change to the pinned scorer requires a visible protocol revision before scoring, not a silent fix based on results.

## Fixed detector and calibration

- Fit only on the two Day 2 files, resetting history at every file and every whole-bus gap greater than 1.0 second. A long same-ID interval is not by itself a whole-bus gap. Do not join adjacent file chunks.
- For each ID, collect within-segment same-ID intervals, including observed zero intervals. Pool intervals across fit files with equal weight per interval. Require at least 100 intervals and a positive median reference. Unsupported and unfamiliar IDs are coverage gaps, not automatically attacks or normal traffic. Exclude no IDs; ROAD's 0xFFF handling is source-specific.
- An eligible arriving frame has score max(0, 1 - interval/reference). First observations after file/segment resets are unavailable. A tied same-ID timestamp scores 1 if supported; retain it without jitter or deduplication. This one-sided score cannot directly detect late or absent messages and cannot inspect payload plausibility.
- Use complete windows of 64 consecutive source frames, hop 32, starting at row 0 of each file. Discard no rows to improve support. The score is the maximum eligible frame score; retain all IDs tied for that maximum. No eligible frame means unavailable. Keep finite scores in partially supported and gap-crossing windows, explicitly marked degraded. Full coverage requires all 64 arrivals eligible and no crossed gap. Report trailing unwindowed frames.
- Calibrate only on Day 3, pooling every finite complete-window score, including degraded windows, with equal weight per window. Use q99, q99.5, q99.9 with NumPy method=higher and strict score > threshold. Require at least 10,000 finite calibration windows as a predeclared engineering support floor, not a guarantee of independent tail samples. Save all three cutoffs, calibration counts, and tie/saturation diagnostics before evaluation scoring or joining evaluation labels.
- No persistence, cooldown, score smoothing, online adaptation, ID removal, per-ID cutoff, or attack-informed choice of an operating point. Show all three settings. If a cutoff equals 1, that condition is all-off at that setting. If all three saturate for a condition, stop that condition after calibration and report the collapse; do not lower the cutoffs or spend time scoring attacks for it. Other independently calibrated conditions may proceed.

The whole-bus comparator uses the same complete windows. Fit a single median window span, end time minus start time, across non-gap Day 2 windows with equal window weight; retain zero spans but require at least 100 spans and a positive median. Its window score is max(0, 1 - span/reference_span), so shorter spans mean higher observed frame density. It uses the same relative-float timestamps, calibration floor, three quantiles, strict comparison, and saturation rule as the per-ID condition, with separate frozen cutoffs. A zero-span window scores 1; a missing/nonpositive fitted reference makes the condition unavailable. Evaluation gap-crossing windows retain finite degraded scores. This is a frame-density proxy, not physical bus utilization or bit rate. Do not compare FPRs without also showing the common finite-score window subset and each condition's coverage.

The always-negative and always-positive controls decide on every complete window, including windows unavailable to the candidate. Report their availability as control-defined, with the candidate's coverage beside them. These are metric sanity references, not additional fitted detectors. ID novelty is a coverage diagnostic only. One deterministic profile is sufficient; repeated seeds would add no independent evidence.

## Labels, events, and attribution

An evaluated window is positive if any of its 64 original row labels is 1. Never replace frame labels with interval membership: the intake found 7,462,240 label-0 rows inside annotated intervals. Treat clean-file negatives separately from negative windows in attack files, and split attack-file negatives into inside/overlapping versus outside interval context.

Use the pinned metadata reader with its 37 specific comma repairs and ordered duplicate-property preservation. The three explicit aliases are frozen in the config. Retain every interval occurrence with its field name and occurrence index. Expand endpoints by one recorded tick for consistency with the intake; merge overlapping/touching intervals into union components for event counting. Preserve the original unexpanded onset for recorded-delay calculations, clamping only a within-tolerance negative delay to zero.

For unambiguous real/masquerade captures, each union component is an event. Report two distinct outcomes:

1. Retrospective overlap: a flagged positive window contains a positive-labeled row in that component, even if the window finishes after the component ends.
2. Alert available during the annotated event: such a window also ends within the expanded component. Delay is its end time minus the original event onset. Report misses and fractions detected by 0.1, 0.5, 1, and 5 recorded seconds and by event end, with all events in each denominator. These times are descriptive, not accepted response requirements. No-hit delays are null, never zero.

For Multiple_attacks_2, both injection_interval_5 values remain preserved, but individual subattack assignment is unresolved. Report window metrics and two capture-level booleans: any retrospective overlap hit in the union, and any qualifying hit available within its corresponding union component. Exclude it explicitly from per-event/subattack recall and latency denominators. Do not silently count it as six independently interpreted events. Primary real-injection window recall includes all 26 real captures; per-event recall uses the 25 unambiguous real captures and must state its exact event count and the excluded capture beside the result.

For real and masquerade data, distinguish an overlap hit from a positive-labeled frame that itself crossed the threshold. Record crossing-ID counts and whether the flagged window's evidence came from positive or background frames. Target-ID agreement may be an additional field only where metadata target semantics are unambiguous; otherwise mark unavailable. Neither agreement nor a source annotation proves physical causation.

The rate comparator has no per-ID or per-frame score to attribute. Its event overlap/delay and window confusion results are comparable, but per-ID crossing attribution is unavailable rather than copied from the timing condition.

Suspension is a separate diagnostic population. Its interval-wide positive rows are remaining traffic, not injected malicious frames. Report its window/interval overlaps without positive-frame injection attribution or claiming the timing rule detects missing messages. Do not include suspension or masquerade in the primary real-injection recall headline.

## Required results and denominators

Report counts before percentages, by capture, source folder, and population. For clean evaluation, show per-day results, pooled counts/exposure, and the range across four folders. Pooling weights long captures more heavily; do not call windows, files, or derived pairs independent drives, and do not give confidence bounds that assume they are independent.

| Measure | Definition |
| --- | --- |
| Window FPR | Flagged negative windows / finite-score negative windows; report fully covered subset separately. Controls use all complete negative windows. |
| Unconditional window recall | Flagged positive windows / all positive windows, including unavailable positives. Report available-only recall as a secondary diagnostic. |
| Precision | Flagged positive windows / all flagged windows within the declared population. Keep clean-only and attack-capture populations separate; no deployment prevalence claim. |
| Outcome table | Positive, negative, unavailable versus label; show ordinary FN among scored windows and unavailable positive count separately. Unavailable is never a healthy negative. |
| Clean false-alert burden | Connected components of flagged non-gap window support / observed clean hours. Merge touching support within each capture only; no arbitrary cooldown. |
| Observed exposure | Sum adjacent nonnegative bus intervals <= 1 second, divided by 3,600 for hours. Exclude gaps >1 second; report excluded duration and reset counts. |
| Retrospective occupancy | Union duration of flagged non-gap complete-window intervals / union duration of all non-gap complete-window intervals. Report numerator and denominator, zero-duration supports, and unwindowed exposure. This is not notification delivery duration. |
| Coverage | Unknown/unsupported IDs, first arrivals, ties, partial/gap windows, unavailable windows/positives, and finite/full-coverage time support. |

Zero denominators produce null. Keep zero-duration point windows in frame decisions and component accounting, but they contribute zero occupancy time. Episodes are counted per capture then added, never joined across files. Episode rate alone is misleading: all-on may produce one long episode, and higher thresholds can fragment an episode. Always present FPR and occupancy beside episode rate.

Count and report flagged gap-crossing windows separately. They remain in model-only window metrics but are excluded from episode/occupancy accounting, so these rates do not silently stand in for all model decisions.

Event counts/delays follow the previous section and include unscorable misses. Five paired real/masquerade comparisons must be retained; family grouping beyond the source real/masquerade/suspension labels must be explicit, not guessed from favorable results. Record actual CPU time and software versions for reproducibility, without converting batch processing time into live end-to-end latency.

## Implementation handoff and stopping rules

1. Implement a source-specific importer and explicit contract validator. Reuse the pinned reader/scorer and add the specified scalar rate comparator; keep labels and annotations in the evaluator. Stream input into compact per-capture artifacts and use one capture at a time. Do not materialize 126 million Python frame objects or launch parallel fits. Exact medians may use disk-backed interval arrays if needed; no undocumented sampling or approximate quantiles.
2. Recheck raw hashes/counts while importing once, validate all 48 assignments and known/provisional group edges, and record prepared-data/code/config hashes. Reject new cross-partition duplicate/range/boundary evidence. An unresolved lineage warning remains visible even when these checks pass.
3. Before real scoring, verify fixtures for row alignment, ties, resets, strict cutoff equality, unsupported IDs, duplicate interval preservation, constant controls, event-end delays, and label-blind decisions. Do not import public payloads into test fixtures. These are implementation acceptance requirements, not tests run in this planning pass.
4. Fit and calibrate into a fresh immutable run directory, then lock profile/cutoff hashes. Evaluate only after protocol gates pass. Preserve old reports. Write capture metrics, day/population summaries, events, pair comparisons, coverage, provenance, checksums, and limitations. A completed run must account for all 48 inputs, with skipped outcomes explicitly listed if a calibration gate stops execution.
5. If counts/hashes/schema disagree, calibration support fails, or code/inputs change after locking, stop with evidence. Do not restart an active run or overwrite partial artifacts. A resumed run must verify the same profile, thresholds, source, and ledger.

Completion means the experiment is reproducible and its tradeoffs are visible, not that the detector passed a safety target. No operational false-alert budget or response requirement has been established. If real injection scores fail to provide labeled-frame evidence or clean burden remains poor at all fixed settings, close this candidate as insufficient. If a limited useful pattern appears, confirm it on independently documented recordings before adding complexity or presenting it as reliable. Any further mechanism or threshold redesign belongs to a new version; this exposed evaluation cannot become blind evidence again.

The next implementation can proceed under this exploratory scope. Independent-session certification, live monitoring, CARLA, fleet-wide transfer, vehicle safety, and end-to-end deadlines remain outside the evidence. Reviewers checked partition logic and detector/metric assumptions separately; source consistency and artifact checks were performed without model execution.
