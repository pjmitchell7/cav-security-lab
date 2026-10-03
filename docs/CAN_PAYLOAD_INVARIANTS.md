# Payload invariant channel: bounded development study

## Purpose

The controlled timing study showed that timing-preserving payload edits do not change an early-arrival detector's outputs. Add a separate observation of payload contents rather than treating timing alarms as payload protection. The immediate recipient remains a researcher reviewing recorded traces; no operational alarm, response deadline or missed-attack budget has been established.

This channel reports contradictions with bits that stayed fixed in benign fitting recordings. Those observed invariants are not a vehicle specification, proof of malicious intent, sender authentication, valid checksums or correct actuator commands. A new normal operating mode can contradict them. Changing bits, plausible replayed values and manipulations that respect the learned mask can remain invisible.

## Architecture choice

Keep payload contradictions, timing evidence, message coverage and process health separate. Unknown identifiers and unseen message lengths are coverage warnings, not attack detections. This change supplies an offline scorer; it does not replace the existing neural comparison or integrate a channel into the supervised replay. A later adapter would need parity, delivery, bounded-memory and fault acceptance of its own.

The informed Franklin review favored stable-bit masks over Hamming transition novelty for this first check. Masks give exact byte/bit attribution without introducing predecessor state, counter-carry assumptions or transition models. Temporal payload modeling may be useful later, but this study does not establish which signals or transitions have security meaning.

## Frozen rule and data

Use the same previously examined ROAD preparation and assignments: seven complete benign fitting captures (11,434,857 frames), two complete benign calibration captures (1,996,476 frames), and the first 131,072 rows of each of three exposed clean evaluation captures. Each prefix begins at the actual capture boundary. They are development recordings, not fresh or statistically independent confirmation.

Fit a separate profile for each exact `(CAN ID,DLC)` pair. Bitwise AND/OR across all fitting rows identifies bits that never changed. Only bytes within DLC contribute; padded bytes cannot become evidence. Groups need at least 100 fitting frames and one stable real bit to be scorable. Retain fitting counts, capture presence, stable masks and stable values even when a group is unsupported. ROAD filler ID 4095 remains excluded for this source-specific anonymization reason; that exclusion must not transfer to other datasets.

For an eligible frame, score `violated stable bits / learned stable bits`. Return the exact violating bit mask. Excluded IDs, unknown IDs, unseen DLC pairs, low support, empty active payload and no learned invariants remain explicit unavailable reasons. The score ignores labels and derived timing fields.

Complete native windows contain 64 rows with hop 32. Their score is the maximum finite eligible frame score, or unavailable if none are eligible. Partial coverage stays visible. Source bus gaps above one second are reported; the frame-independent payload score does not reset or change at those gaps. Fully covered windows require all rows eligible and no gap crossing.

Calibrate q99, q99.5 and q99.9 higher-quantile cutoffs on all finite complete windows from the two benign calibration captures. Require 1,000 finite calibration windows. The primary point is q99.5 with strict `score > cutoff`; every point is reported without selecting a winner after outcomes. Save the profile and thresholds before loading evaluation frame values. The operating points are research choices, not operational false-alarm promises.

Normalization weights groups differently: one violated bit scores `1/64` in a group with 64 learned invariant bits and `1` in a group with one. Report that denominator and group support. Neither score means a physically dangerous command was issued.

## Fixed counterfactual experiment

Reuse decimal IDs 1760 and 14, selected by the prior benign timing profile rather than payload coverage. Reuse its predetermined two-second burst at one third of each prefix's elapsed time, capped at 20% of the span. A source gap overlapping a planned burst makes the perturbation unavailable; do not move it.

For each target, change the first or last real byte using XOR masks `0x01`, `0x80` and `0xFF`. Last byte means the row's `DLC-1`; zero-DLC rows are untouched. Preserve IDs, DLC, timestamps, labels, other bytes and row membership. The masks are selected before learning which bits are invariant. This deliberately includes the earlier `0x80` mechanism and extends it; the hypothesis is informed by exposed development outcomes, not a reserved confirmation test.

Three controls plus 36 planned payload cases yield 39 cases. No-mutable-row cases keep zero opportunity denominators. If a changed row has DLC one, first/last edits are identical; mark duplicate transformations rather than pretending they add independent evidence.

Count a new attributed hit only when an actually edited target frame crosses the primary cutoff and its eligible clean counterpart did not. Global background-alarm overlap does not count. Event hits also require the edited row to belong to a complete scored window and fall within the declared half-open burst. Unwindowed tails and unavailable counterfactuals remain visible. Report windows containing eligible edited target rows separately from globally finite windows scored on unrelated IDs. Save the first frame-evidence onset offset and the earliest qualifying window-end offset separately; neither is wall-clock or end-to-end detection latency. Changes to varying bits can be deliberate misses even when every frame is scored.

Save source/configuration/implementation hashes, original and transformed frame digests, mutation masks, per-frame explanations, native scores, control scores, attribution and coverage arrays. Report clean burden per capture, all cutoff results, group/bit coverage, stable-bit versus variable-bit edits and conditional target opportunities. Calibration, whole-detector false flags and attributed changed-frame hits have different denominators.

## Acceptance and stopping point

Invented fixtures precede real fitting or scoring. They cover label isolation, purity, chunk equivalence, capture counts, active/padded bits, stable-bit hits, deliberate variable-bit misses, unknown pairs, unsupported groups, profile validation, gap/window status, strict equality, saturation, mutation integrity, attribution and export round trips. The receipt binds the exact implementation and configuration; completion rechecks those hashes and declared inputs.

Stop after the fixed grid and a saved-artifact review, even if the result is negative. Do not drop troublesome identifiers, choose different bits, relax cutoffs or launch another model after outcomes. Scarce supported masks or excessive clean burden remain evidence to report. Operational acceptability cannot be decided without a recipient's review and miss budgets. No result promotes this channel into live protection.

The independent recording request remains necessary for stronger evidence. This study adds no CAN hardware acquisition, CARLA linkage, vehicle-safety, fleet-wide or end-to-end performance validation. No GPU or neural training is needed; reference fitting still processes the declared benign recordings.

## Reproduce

From the project root, use a fresh output directory:

```powershell
.\.venv-can-replay-cpu\Scripts\python.exe -m scripts.evaluate_can_payload_invariants --accept-only --config examples\can_payload_invariants_v1.json --receipt runs\reports\can-payload-invariants-v1-fixtures-20260930.json
.\.venv-can-replay-cpu\Scripts\python.exe -m scripts.evaluate_can_payload_invariants --config examples\can_payload_invariants_v1.json --source-root . --receipt runs\reports\can-payload-invariants-v1-fixtures-20260930.json --out runs\reports\can-payload-invariants-v1-20260930
```

Source HEAD at design capture is `6431985eb43f03727ae0ca7bfe8df2c85b8c4693`, with substantial existing uncommitted work. Hash-pinned source snapshots accompany the run. Python/NumPy versions are recorded; the CPU environment shares some installed dependencies and is not a fully locked deployment image.

## Results, 2026-09-30 America/New_York

All 39 cases completed with external exit code 0. The gate passed 25 invented-fixture tests plus root checks for actual-byte transforms, target attribution, globally finite windows with unsupported edited targets, strict/saturated cutoffs and saved-array round trips. An independent informed reviewer checked the saved outputs and source records without rerunning the detector or refitting masks.

### Calibration and coverage

The profile contains 106 observed `(ID,DLC)` groups: 105 supported groups and one explicitly excluded ROAD filler group. It learned 4,089 fixed real-bit positions across those groups. Counts and capture presence for all 106 groups were independently reconciled against fitting rows. This inventory is not a fraction of attacks covered or a physical signal specification.

All q99, q99.5 and q99.9 higher cutoffs are exactly `0.0` from the same 62,387 finite calibration windows. Both calibration captures produced zero flagged windows. Of 1,996,476 calibration frames, 1,870,500 were eligible and 125,976 were excluded filler rows; every calibration window contained some eligible evidence, but none had every frame eligible because excluded filler rows were present. The profile and threshold files were saved before evaluation loading/scoring; ordered timestamps and hash records are preserved.

The two target groups both occur in all seven fitting captures: ID 1760/DLC 8 has 510,163 fitting frames and 8 learned stable bits; ID 14/DLC 8 has 468,695 frames and 40 stable bits. Both have 64 active bits per frame. The selected targets were inherited from the benign timing selection, not chosen for payload coverage.

### Synthetic payload observability

There were 30 effective cases, each modifying 200 rows, plus six no-op ID-14 cases in the dyno interval. No changed row had DLC one, so no first/last duplicate transformation occurred. The effective cases contain 6,000 perturbed row instances drawn repeatedly from the same 1,000 original event rows; they are not 6,000 independent samples.

| Target and changed byte | XOR 0x01: attributed event cases | XOR 0x80 | XOR 0xFF |
| --- | ---: | ---: | ---: |
| ID 1760, first | 0/3 | 3/3 | 3/3 |
| ID 1760, last | 0/3 | 0/3 | 0/3 |
| ID 14, first | 2/2 | 2/2 | 2/2 |
| ID 14, last | 2/2 | 0/2 | 2/2 |

Six dyno ID-14 plans have zero changed rows/opportunities and do not constitute attack examples. Across the 30 effective cases, 16 gained newly crossing target-frame evidence and 14 were missed. The 14 misses changed no learned stable bits, despite eligible target frames and finite whole-window scores. ID 1760's last byte has no invariant mask; ID 14's last byte only has its low bit fixed in fitting, making `0x80` invisible there.

There were 3,200 newly crossing edited-frame instances and 2,204 attributed opportunity windows out of 3,912 opportunities. All 6,000 edited instances were eligible; unavailable target counterfactuals and unwindowed edited rows were zero. These counts describe predetermined synthetic content changes, not malicious command semantics or general attack recall.

Only 9 of the 30 effective cases added any whole-detector window alarm (525 newly flagged windows total). The seven attributed-hit cases in long driving were entirely inside already-flagged clean windows. There were 1,225 background-only overlapping flags across the effective cases. New target evidence inside a pre-existing alarm and a new alarm are different outcomes. The fixed cutoff grid gives identical results at every point.

### Clean false-alert burden

| Prefix assigned benign by the preparation | False flags / windows | Window FPR | Connected episodes | Occupied observed support |
| --- | ---: | ---: | ---: | ---: |
| Dyno benign anomaly | 656/4095 | 16.020% | 301 | 25.05% |
| Driving diagnostics | 2539/4095 | 62.002% | 943 | 84.87% |
| Long driving | 3728/4095 | 91.038% | 58 | 92.42% |

Pooled false flags are 6923/12285 (56.353%), with no unavailable whole-window decisions. Eligible frames are 120,038, 122,803 and 122,803 respectively; remaining rows are the declared filler exclusion. A finite window therefore does not mean every message/bit is monitored. All operating points have the same zero cutoff and false-alert results.

These are short, exposed, overlapping-window recordings. Connected episodes and occupied support are retrospective spans without debounce; occupancy subtracts source gaps. They do not represent notifications delivered to an operator. In the long-driving prefix, only 58 connected episodes accompany 92.42% occupied support because nearly continuous alarms merge together. A lower episode count alone would misleadingly suggest less burden.

All fitting and calibration capture names belong to the dyno collection, while two evaluation prefixes belong to highway/street driving. High clean contradictions are consistent with unrepresented benign operating conditions; the capture names and violations do not identify which physical signals or maneuvers caused them. No signal decoding was done, and no troublesome IDs or bits were removed after outcomes.

A separately labeled, post-run descriptive union with the historical timing channel verifies identical original row hashes and native window bounds. Combining either-channel alarms would flag 694/4,095, 2,542/4,095 and 3,728/4,095 clean windows (16.947%, 62.076%, 91.038%). It does not solve the false-alert problem. This analysis is not a combined deployment and did not retrain or rescore either channel.

### Runtime and evidence

Total offline CPU wall time was 49.486 seconds, including source hashing, fitting, calibration, perturbation scoring, analysis and artifact writing. Reference fitting took 2.389 seconds. Whole-prefix score calls took 0.263 to 0.379 seconds and exclude transforms, analysis and file IO. No neural training or GPU was used. These are neither individual-arrival nor end-to-end deployment latency measurements.

The first attributed frame-evidence onset offset and first qualifying window-end offset are saved separately on the recorded clock. A window decision requires its last row; its end offset cannot be replaced by the earlier frame timestamp. No delay value implies that a live alert arrived in that time.

Frozen configuration SHA-256: `4d40098f250912323aa8ccdc80147e413357a98d2fd6241a6f745aa2ea572276`. Profile SHA-256: `39676883c6d23b93b0a475f9cbf1516ef21eb4e0c4e6d30154a91961e44b1afa`. The initial packet has 91 hashed artifacts plus its checksum list; the post-run report, launcher receipt, review and descriptive union have a separate checksum list. Source commit is unchanged; required uncommitted implementation snapshots are included.

### Decision and next research gate

Complete this as a negative result for a broadly useful invariant alert channel on these development recordings. Preserve the implementation as an interpretable diagnostic baseline, with exact bits and unavailable reasons. Do not connect it to operator alarms or vehicle actions, relax cutoffs, discard high-alert IDs, or launch another architecture to make this result look favorable.

The next useful step is to secure representative benign enrollment, calibration and evaluation recordings for the intended driving conditions, with vehicle/bus identity and recording lineage. Collection context and signal meaning need evidence. If authorized signal definitions or DBC descriptions are available, they can support a separately specified semantic check; masks inferred from observed bytes cannot replace them. The advisor recording request remains drafted and unsent by this task.

This result leaves timing evidence, payload contradictions, coverage warnings and supervised delivery as separate concerns. It adds no live CAN, CARLA linkage, actuator response, vehicle-safety or fleet-wide validation.
