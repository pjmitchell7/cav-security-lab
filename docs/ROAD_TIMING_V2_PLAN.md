# ROAD timing v2 implementation plan

Decision fixed 2026-09-29 after the [v1 mechanism diagnosis](ROAD_TIMING_DIAGNOSIS.md). This is a bounded correction and sensitivity comparison on inspected data. It is not new confirmation and does not change historical results.

## Purpose

Determine how documented source semantics and timestamp representation affect the failed cutoff. The immediate milestone is a correctly interpreted timing experiment with traceable results. Improving the score is not an acceptance criterion.

## Three fixed conditions

| Condition | Change | Purpose |
| --- | --- | --- |
| A: frozen v1 | Reuse original profile, cutoff, and recorded results | Preserve the comparison anchor |
| B: source-aware eligibility | Keep existing float timestamps; exclude only ROAD's `0xFFF` from individual-ID recurrence scoring and fit eligibility | Isolate the effect of the merged filler stream |
| C: exact source arithmetic | Same eligibility as B; read raw decimal timestamps into exact integer units before differencing and fitting intervals | Measure timestamp representation sensitivity |

Report all three conditions. No parameter sweep, removal of unexplained IDs, or selection of a winning condition using attack labels. Keep window length 64, hop 32, minimum 100 valid training intervals per supported ID, one-second bus-gap reset, per-ID median reference, max arrival score, benign-calibration q99 `higher`, and strict-greater decisions. Record saturation, ties and unavailable scores explicitly.

Fit B and C from the same seven benign training captures and freeze each cutoff using the same two benign calibration captures before evaluating attacks. Target patterns and labels are evaluator inputs only. C requires newly fitted exact-interval medians; reusing rounded v1 medians would not fully isolate arithmetic. Validate the source's decimal precision rather than silently rounding extra digits. Use an exact common unit large enough for every accepted source timestamp and overflow-check conversions; subtract before any floating score calculation.

Retain every source row and current capture/window identity. Filler rows still contribute to bus chronology, source-gap detection, window membership and exposure denominators. Give them an explicit obfuscated-source coverage status. They must not become ordinary healthy/scored frames. Preserve the original strict full-coverage metric; if excluding filler makes that population empty, report a zero count and null metric. An additional named coverage measure may describe identifiable frames but must not replace the original denominator.

For C, assert raw-to-prepared row counts, order, CAN IDs, DLC and payloads. Validate that each raw timestamp converts to the stored float value before using the exact representation. Keep existing prepared labels for comparison and audit any exact-time endpoint membership disagreements separately. Do not silently relabel the two already documented correlated-signal endpoint rows. Source and derived artifacts need hashes, and output directories must be new.

## Reports and interpretation gates

For every condition retain per-capture, clean versus attack-context FPR, positive-window recall, counts, coverage, alert episodes/hour, and window-support occupancy. Add calibration ownership by ID, per-target positive-frame score/interval summaries, all crossing IDs, and attribution to positive frames versus other same-ID frames. Preserve all 13 original/derived pair comparisons and fuzzing as a separate family. Match old v1 metrics before interpreting differences.

For each supported ID convert its threshold into an implied interval bound. Compare those bounds with the source measurement limitation recorded in the diagnosis. Any bound below that stated accuracy is measurement-limited. If this still governs relevant target detection in the corrected conditions, stop timing-threshold optimization on ROAD and report the limitation. Exact arithmetic improves numerical fidelity only; it does not improve clock accuracy or establish a physical error bound. Do not invent a threshold floor after looking at test outcomes.

If corrected calibration exposes the expected original/derived contrast, report that contrast alongside the measured false-alert burden. No operational alert budget has been specified, so do not label that burden acceptable or useful for deployment. Selecting a deployment candidate requires an alert budget and missed-event requirement defined before selection. Freeze the complete source-aware rule before separate-data evaluation. If ordinary known IDs still dominate the calibration tail, inspect benign-only interval structure before proposing per-ID score calibration as another experiment. If target timing still does not separate, payload/sequence evidence becomes a separate hypothesis. None of these branches authorizes an immediate neural-model sweep.

Fix event delay in the new evaluator/report using earliest hit-window end minus first positive timestamp in the event. Keep historical reports and annotate their obsolete delay interpretation. Verify that this correction alone leaves hits and scores unchanged. Distinguish event delay from local window support and from unmeasured end-to-end processing latency.

## Meaningful implementation checks

Check filler masking without dropping rows or altering window alignment; all-filler and all-unscorable windows; strict full-coverage denominators; source gap boundaries; first observations versus timestamp ties; exact one-microsecond intervals at different large clock origins; malformed or excess-precision timestamps; profile and cutoff serialization; test-label independence; and exact-threshold equality. Add an event-delay fixture whose first alert is well after event onset and whose later alert has shorter local window support, so the old formula demonstrably fails. Reproduce v1 decisions before comparing new conditions.

Completion means a saved report with all conditions, frozen fit/calibration evidence, artifact hashes, source-semantic coverage, and corrected delay definitions, even if performance remains poor. Expected compute is CPU analysis; no GPU training is required for this milestone. Runtime has not been forecast.

## Separate-data gate

CAN-MIRGU is the next candidate for a metadata/access review. Its creators describe roughly 17 hours of benign recordings, real injection cases, and separately simulated attacks. Their public repository organizes benign data by day. [Creator paper](https://www.ndss-symposium.org/ndss-paper/auto-draft-482/), [creator repository](https://github.com/sampathrajapaksha/CAN-MIRGU).

Before scoring, inventory provenance, license/access, units, timestamp accuracy, anonymization, label rules, shared capture lineage and previous project exposure. Reserve complete benign days and related attack families/capture groups according to a written split before feature work. Check whether attack recordings share sessions or derive from reserved files. The metadata review must resolve which partitions can support a new held-out evaluation; a new dataset name alone does not guarantee independence.

No CAN-MIRGU frames have been downloaded or scored in this planning pass. A local docs/examples/scripts search found no references, which does not prove that nobody has previously inspected it. AutoHack P-CAN remains a weaker freshness claim because of its relationship to previously examined C-CAN sessions. Neither option requires CARLA or immediate physical-lab access.


## Implementation result

Completed 2026-09-29. The [measured results](ROAD_TIMING_V2_RESULTS.md) and [checksummed report](../runs/reports/road-per-id-timing-v2-20260929-final/report.md) cover all three fixed conditions. The B/C source-aware rules exclude only ID 0xFFF while retaining row and window alignment. Exact timestamp parsing reproduced the same classification decisions as float timing. The source-aware timing rule remains weak: 0.324% positive-window recall at 0.646% pooled clean FPR, with 17 of 29 annotated events hit.

The event-delay field now uses the earliest hit-window end minus the event's first positive-frame timestamp. Historical v1 reports and data remain unchanged. Focused unit tests cover filler exclusion, raw-to-prepared alignment, exact timestamps, and event-onset delay.

Do not continue selecting timing thresholds on this ROAD test split. Before another calibration method is proposed, define the alert budget and missed-event requirement, then inspect the benign calibration behavior of ordinary ID 778. The next evidence gate is the planned CAN-MIRGU provenance, license, session-lineage, and partition review. A new dataset label alone is not enough to claim fresh validation.
