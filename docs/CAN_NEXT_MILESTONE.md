# Next milestone: trustworthy CAN recording partitions and useful alert metrics

Decision recorded 2026-09-29 America/New_York. This is a planning decision following the completed ROAD timing v2 comparison.

## Direction and reason

Build toward a passive monitor enrolled on benign recordings from one vehicle and evaluated on separate complete recording sessions. Cross-vehicle transfer remains a research question. This narrower milestone tests whether a detector can remain useful after a recording session changes, while keeping attack decisions, unfamiliar-message coverage, and processing health distinct.

The latest ROAD timing rule recalls 154 of 47,537 positive windows (0.324%) and flags 2,163 of 334,938 clean windows (0.646%). Its 17/29 event hits mean window overlap with an annotated attack, not proven causal detection. The saved capture rows contain 1,070 raw connected false-alert episodes over 1.286095 observed benign hours, approximately 832/hour. The original rule had 553 episodes over that same exposure, approximately 430/hour. These are retrospective overlapping-window episode rates, not notifications delivered to an operator or predictions for arbitrary future driving.

Those rates are derived from the existing v2 metrics_by_capture.csv, without a new experiment. Per-capture results remain essential. A sub-1% window FPR is therefore an inadequate stand-alone success claim. More precision in timestamp arithmetic did not change the test decisions. See [ROAD v2 results](ROAD_TIMING_V2_RESULTS.md) and the [saved capture table](../runs/reports/road-per-id-timing-v2-20260929-final/metrics_by_capture.csv).

## What is decided now

1. Complete a CAN-MIRGU inventory and partition validator before detector changes or another training study.
2. Preserve ROAD as inspected development evidence. Any inspection of ordinary ID 778 stays limited to benign data and cannot justify silently excluding it or retuning against ROAD attack outcomes.
3. Use separate sessions from a known vehicle as the next proposed scope. Enrollment does not by itself solve detection, and the existing negative results remain relevant.
4. Preserve the passive, label-free scoring boundary. Unknown identifiers, unsupported timing profiles, unscorable inputs, and monitor faults are separate evidence fields.
5. Evaluate a fixed set of operating points and report the whole tradeoff. Operational safety limits have not been established.

The inventory checker and the author-Drive source intake are implemented. The latest results show usable record syntax and label-to-interval consistency, but session lineage, Drive-release use terms, and independent-session claims remain unresolved. The next step is to freeze a bounded exploratory evaluation contract. No model training is ready until the folder grouping, split, detector candidate, windows, calibration rule, and alert metrics are written down.

## Immediate implementation brief

The original implementation below is complete. The follow-on task is specified in [CAN-MIRGU intake](CAN_MIRGU_INTAKE_PLAN.md).

Add an offline, metadata-only capture inventory format and partition checker. It takes a local inventory plus referenced provenance evidence and emits a machine-readable status and a short human-readable report. It does not download datasets or need GPUs, CARLA, or a physical CAN testbed.

Each capture record needs:

- Stable capture ID, dataset/release identity, source URL or file ID, path, content hash when acquired, and verification date. Capture kind and assigned partition each need an explicit reason; evidence-backed capture-kind status is distinct from the proposed partition decision.
- Vehicle and bus identity with an evidence reference; unknown values stay explicit.
- Acquisition day, session/drive identity, lineage group, parent capture IDs, and evidence-backed resolution status for each relationship. Unknown acquisition day or session lineage blocks a reserved split.
- Kind: benign, real injection, derived masquerade, derived suspension, or unresolved.
- Proposed partition: fit, calibration, evaluation, excluded, or unassigned. Record evaluation population separately as clean or attack; this is distinct from real/derived capture kind.
- Timestamp unit/origin/accuracy status, ordering policy, label semantics, anonymization status, and format status.
- Prior project exposure, allowed-use evidence, redistribution status, and unresolved issues.

Release-level facts may be stored once and referenced from captures. Keep source acquisition records separate from proposed partition assignments. Clean evaluation and attack evaluation records may share one evaluation partition; their dependence remains explicit. Every status needs an evidence reference or an explicit unknown; a Boolean marked verified without evidence is insufficient.

The checker must reject duplicate IDs, missing or cyclic parent references, attack records proposed for benign fitting/calibration, conflicting fit/calibration/evaluation assignments within a verified session or source/derivative group, and exact duplicate content crossing those partitions. A benign parent and its derived attack may have different evaluation populations within the same evaluation partition. Excluded and unassigned records are not scored partitions and must remain visible in the audit. For a proposed confirmatory split, unknown required lineage, use terms, or format fields yield not-ready. Distinguish invalid structure from incomplete evidence, and never silently discard an unresolved record.

Whole-file hashes catch exact duplicates only. Mark partial overlap/continuity checks pending until acquired data can be checked. Different filenames or different day folders must not be promoted automatically to independent sessions. Unknown relationships must not be converted into unique session IDs.

The reviewed 19,553-byte attack metadata file has 37 trailing commas and one repeated `injection_interval_5` key in record index 30. The pinned reader may remove the known commas in memory only after the source hash matches, but it must preserve duplicate properties as ordered pairs and report their names/positions. Do not convert them to a normal dictionary or choose a value. The collision remains unresolved for semantic label use; any parser that flattens it must reject the file.

The initial report may legitimately say not-ready. Completion means it accurately explains the evidence and blockers and lists the proposed partitions and groups, not that all recordings pass.

Meaningful implementation checks should cover a valid disjoint example, a parent/derivative partition conflict, a valid benign-parent/attack-derivative evaluation pair, a shared-session conflict, a duplicated hash across partitions, a missing/cyclic parent, unknown provenance, deterministic serialization, and explicit trailing-comma repair that never changes quoted content. Use invented fixture records; do not embed public traffic, private paths, or credentials in fixtures.

## Evaluation contract to freeze after inventory

Detector selection remains open until the source and label checks establish what the data can test. Favor one interpretable candidate with simple controls before considering another neural sweep. ROAD's special 0xFFF exclusion must not be transferred to another dataset without source evidence.

The provisional operating-point design is a fixed three-point benign-calibration grid: q99, q99.5, and q99.9, with the higher quantile rule and strict score-greater-than-cutoff decisions. These are research comparison settings, not accepted false-alert limits. Before any fit/scoring, freeze the candidate's features, support rules, windowing, gap handling, capture weighting, episode construction, and exact split. Preserve all three results; choosing one after final attack outcomes consumes the holdout and becomes exploratory.

Episodes/hour is not monotonic in threshold: nearby alert regions can merge into one long episode. Do not minimize episode count alone or binary-search it. Always show raw window FPR and occupied time beside episode counts. A permanently alarming control and an all-off control expose misleading success criteria; unavailable outcomes must remain visible too.

The eventual report must include:

| Measure | Definition and safeguard |
| --- | --- |
| Clean false-alert burden | Raw connected flagged-window episodes / observed benign hours; counts, exposure, per-session results and pooled result. Declare source-gap exclusions. |
| Raw window FPR and occupied time | FP / scored benign windows, plus union of flagged window support / complete window support. Report support and unavailable counts separately. Occupancy is retrospective, not delivered-alarm duration. |
| Unconditional attack recall | Detected windows/events divided by all positive windows/prespecified events, including unscorable cases. Separate real injection, derived attacks, and attack families. |
| Detection delay | Earliest hit-window end minus annotated event onset; show misses and fractions detected by elapsed time. Conditional delay summaries alone are insufficient. |
| Attribution | Report overlap hits separately from target-ID/frame evidence. Missing target agreement is a limitation, not proof of the model's causal mechanism. |
| Coverage and health | Unfamiliar identifiers, detector-specific support gaps, unscorable exposure, resets, stale periods and scorer failures. Failure to score never becomes a healthy negative. |

Clean captures and negative background inside attack captures remain separate populations. Window labels for suspension require their own event/interval interpretation because removed frames cannot be positively labeled rows. Compare complete sessions; overlapping windows, derived samples and repeated seeds do not create independent drives.

A research aspiration such as one false alert per hour or 90% of events detected within one second would be a chosen goal, not an established requirement. I have not adopted those numbers as pass/fail limits. A deployment deadline and acceptable missed-event rate need a specified protected function, observation path and consequences; this phase produces the evidence to make that choice.

## Stop and decision points

- If metadata cannot establish independent acquisition groups, report exploratory status and the missing evidence. Do not present a frozen file split as proof of independent drives.
- Acquire and validate schema, chronology, duplicates/overlap and label alignment before deciding the final partition or developing features. Log source-validation exposure, and reserve detector score outcomes. Freeze the partition and detector protocol before fitting/scoring; structural inspection does not establish untouched or independent evaluation evidence.
- If the eventual fixed comparison shows no useful separation at any declared point, document that outcome. A model redesign requires a separate development decision and later fresh confirmation.
- The existing synchronous monitor cannot preempt a stuck scorer. This partition milestone does not close overload, callback isolation, live input, or end-to-end latency requirements.

## Handoff and completion

The implementation task is the inventory/checker and its reviewable report. Source code, data import and detector training are separate steps. Existing [monitor contracts](CAN_MONITOR.md), [security evidence requirements](SECURITY_ENGINEERING.md), and [previous evaluation definitions](CAN_NEXT_EXPERIMENT.md) remain applicable.

Planning review used two separate reviewers: dataset provenance/access and monitoring/evaluation criteria. Their findings were checked against local documents and primary public sources. No detector was trained or changed in this planning pass. Local source HEAD: 6431985eb43f03727ae0ca7bfe8df2c85b8c4693, with pre-existing uncommitted work.


## Implementation result (2026-09-29)

Added `cavlab/capture_inventory.py`, the `scripts.audit_can_capture_inventory` command, and `examples/can_capture_inventory_template.json`. The checker separates invalid inventory structure from evidence blockers and only reports readiness when a single-vehicle fit/calibration/evaluation plan has cited source, session, lineage, timing, acquisition-day, kind, label, and use-term evidence. It rejects attack fitting/calibration, verified session/lineage/hash leakage, parent cycles, missing parents, duplicate IDs, and source derivatives placed in different active partitions. Clean and attack records may share an evaluation partition; evaluation population stays a separate field.

The starter inventory deliberately contains one unassigned placeholder. Its [first audit](../runs/reports/can-mirgu-inventory-04/report.md) returned `not_ready`, with zero structure errors and five blockers: unresolved use terms and no assigned benign fit, benign calibration, clean evaluation, or real-injection evaluation. This is the expected result, not a model experiment.

Verification: 13 focused unit tests passed; the three new Python files compile. The pinned reader was run against the reviewed public metadata bytes and confirmed 37 in-memory comma removals, 36 records, and preservation of the duplicate `injection_interval_5` pair without examining its values. No capture logs were acquired or scored, and no model, CARLA, or hardware run occurred. The repository already had unrelated uncommitted changes; no commit was made.

## Follow-up source evidence (2026-09-29)

The author-deposited UCI record for CAN-MIRGU identifies dataset 1035 (DOI 10.24432/C5H911), lists a 497.1 MB archive and 48 catalog instances, and states CC BY 4.0. The inventory now treats that UCI package as the candidate source of record and records the attribution. The refreshed audit at [can-mirgu-inventory-05](../runs/reports/can-mirgu-inventory-05/report.md) removed the use-terms blocker but remains not_ready with four partition blockers and zero structural errors. The earlier inventory-04 report is preserved as the first audit. After recording the UCI download failure, audit [can-mirgu-inventory-06](../runs/reports/can-mirgu-inventory-06/report.md) remains not_ready with the same four partition blockers and zero structure errors; the separate [archive check](../runs/reports/can-mirgu-source-verification-20260929/archive-check.json) records why no capture rows can yet be populated.

The current UCI download is unusable pending a valid replacement. This does not prove that the author's GitHub/Drive release is byte-equivalent to the UCI package. The UCI catalog's 48 instances are not evidence of 48 independent drives. The paper documents a 2016 unnamed electric vehicle, candump logging, binary frame labels, benign collection over six weeks, and attack collection on a proving ground. It does not provide a verified map from every file to an acquisition session, nor verified clock origin and accuracy. The follow-up intake decision separates facts needed for ingestion and relative-time exploration from those needed for precise timing or independent-session claims. Inspect an intact author-linked source, record unknowns, and do not promote file/day grouping to verified independent sessions. See the [UCI record](https://archive.ics.uci.edu/dataset/1035/can-mirgu) and [creator paper](https://www.ndss-symposium.org/wp-content/uploads/vehiclesec2024-43-paper.pdf).
## Scope clarification and next task (2026-09-29)

Follow the [intake decision and implementation brief](CAN_MIRGU_INTAKE_PLAN.md). Independent-session confirmation remains a stronger evidence goal; unresolved session dates or physical clock accuracy do not prevent all useful source inspection or explicitly exploratory comparisons. The existing checker remains strict and unchanged. Its readiness status audits declarations and references, not their truth, untouched holdouts or live safety. An intake report must expose these distinctions before a later evaluation contract is frozen.

## Latest intake status (2026-09-30)

The author-Drive intake completed after this milestone's original planning pass. All 48 files were acquired and structurally scanned; 126,663,326 rows parsed, with no malformed lines or per-file timestamp backsteps. The paper documents the 0/1 frame-label semantics, and every positive label in the 36 attack captures fell within the union of metadata intervals. That is a consistency check only. The interval unions contain benign-labeled frames as well. Details, hashes, source boundaries, and limits are in [CAN-MIRGU intake results](CAN_MIRGU_INTAKE_RESULTS.md).

Five real/masquerade pairs share normalized record-body matches at both ends across 256 records, ignoring line-ending differences. The source describes one anonymized vehicle and different benign-road versus attack-proving-ground environments. The six day folders are not verified sessions, so this does not resolve independent-session evidence or cross-vehicle transfer. The UCI license cannot be assumed to cover the separate Drive copy.

Next: freeze an exploratory day-folder grouping and evaluation contract before training. Keep attacks out of fitting and calibration, group known overlaps, separate clean-folder false alerts from benign frames inside attack files, and avoid a broad model sweep. If independent-session or new-vehicle evidence is essential, acquire stronger lineage or choose a source that documents it. No model was trained or scored, and no CARLA or hardware test was run.


## Protocol frozen (2026-09-30)

The [CAN-MIRGU timing protocol](CAN_MIRGU_EVALUATION_PROTOCOL.md) and [48-capture contract](../examples/can_mirgu_timing_v1.json) now define implementation. Use whole Day 2 for fit, Day 3 for benign calibration, Days 1/4/5/6 for clean evaluation, and all attacks only for separate evaluation populations. Possible Day 1/suspension continuity is kept within evaluation; five real/masquerade pairs remain grouped. This is an explicit exploratory scope, not a successful independent-session readiness check. Implement the importer and evaluator next using one pinned timing rule, a traffic-density comparator, q99/q99.5/q99.9, constant controls, and coverage/alert-burden metrics. No new fitting, scoring, training, or CARLA execution occurred during design.

## Latest completed evidence and next milestone (2026-09-30)

The exploratory timing comparison is complete. See [measured results](CAN_MIRGU_TIMING_RESULTS.md): per-ID timing reached 78.35% real-attack window recall at q99 with 1.424% pooled clean FPR, while masquerade recall remained weak. The stricter density comparator was quieter but missed nearly all positive windows. This is one anonymized vehicle under different clean/attack acquisition contexts, not independent-session, cross-vehicle, live, CARLA, or safety validation.

The [post-run acceptance review](CAN_MIRGU_ACCEPTANCE_REVIEW.md) preserves that historical evidence, corrects secondary coverage/control reporting without changing headline results, and adds a required synthetic gate for future evaluations. All 59 gate checks plus 11 reporting-audit fixtures passed. The historical missing pre-run gate remains a limitation; current code cannot resume those historical outputs. No new real-capture scoring or training was done for this review.

The next engineering task is supervised passive replay. First freeze its worker, queue, timeout, coverage, shutdown, and evidence contract. Then implement scorer isolation with bounded input/event queues, explicit scored/delayed/discarded/unavailable outcomes, queue age/drop counters, and fixtures for a stalled scorer, overload, recovery, and damaged artifacts. A callback deadline checked only after return cannot supervise a stuck scorer. Processing health must remain separate from anomaly classification; detections must not issue actuator commands.

The parallel research task is stronger acquisition evidence: fresh documented clean/attack sessions under comparable conditions, grouped by session and lineage before another frozen evaluation. Further optimization on exposed files would be development, not new confirmation. Engineering reliability and detector effectiveness require different evidence and neither establishes fleet-wide or vehicle-safety readiness.

## Supervised replay design ready (2026-09-30)

The [v1 implementation contract](CAN_SUPERVISED_REPLAY_PLAN.md) is reviewed and ready for implementation. It selects parent-owned validation/timing/window assembly, one spawned scorer, and a separately supervised writer. A bounded complete-window job queue preserves lost scoring opportunities in the denominator. Original row identities preserve labels and coverage across delayed replies; evidence slots/bytes are reserved before opportunities are generated. Intentional replay pauses do not become fabricated bus silence.

The contract defines fixed bench capacities/deadlines, limited recovery, nonblocking local transport, artifact versus operational completion, and synthetic fault acceptance before one bounded paired replay. Historical reference source is available in matching HEAD Git blobs. The current `.venv` PyTorch build differs from the old bundle's pinned CPU build, so real-model comparison needs an isolated compatible environment and a provisional candidate export. Synthetic implementation can proceed first. No code implementation, training, real-capture scoring, or test execution occurred during this design pass.


## Supervised replay implemented (2026-09-30)

The [supervised passive replay boundary](CAN_SUPERVISED_REPLAY.md) is now installed. A separate CPU runtime reproduces the historical bundle without changing the GPU environment. All 113 focused acceptance checks passed, and 635 historical/candidate adapter windows matched exactly. The installed replay accounted for 635 windows: 503 returned matching scores, 132 expired before dispatch, and none were silently converted into negative decisions. All 640 evidence records reconciled; operational completion includes the external launcher and clean child exits.

This closes the bounded implementation/acceptance milestone, not the research evidence gap. Queue expiration and delayed scoring remain visible outcomes under the declared bench deadlines, so operational completion does not imply timely or full scoring coverage. Decide observation and delivery requirements before tuning those limits. The next research decision remains acquisition of independently documented clean/attack sessions under comparable conditions and a frozen, small comparison. The CAN-MIRGU timing rule needs its own adapter contract before joining this supervisor; no new model training, live CAN, CARLA, safety, or fleet validation was added.

## Fresh-source decision recorded (2026-09-30)

The [next research plan](CAN_FRESH_EVALUATION_PLAN.md) makes the separate-recording milestone concrete: one enrolled vehicle/bus, unexpected extra messages, fixed interpretable timing/density rules, and explicit alert burden, missed opportunities, and attribution. The local metadata audit found no documented untouched collection ready for this confirmation. HCRL's 2020 challenge release is a conditional metadata-intake candidate; its clean sessions, physical-vehicle mapping, lineage, and terms still require evidence.

This planning milestone ends with a source qualification decision, then a small frozen comparison if supported. A negative or insufficient-evidence result is a completed decision. New tuning requires a new hypothesis and later confirmation. No new captures were acquired or scored, no training was started, and the timing rule was not integrated into the supervisor in this pass.

## HCRL intake decision completed (2026-09-30)

The bounded [HCRL qualification review](CAN_HCRL_INTAKE_DECISION.md) is complete. Reviewed metadata did not establish the required physical vehicle mapping, independent clean groups, and matched attack controls. The archive's internal documentation remains unread behind publisher login; it may resolve some unknowns. This is insufficient qualification evidence, not proof of defective or absent recordings. No capture rows were acquired or scored.

The owner confirmed no recordings are available and requested an [advisor draft](ASSISTANT_HANDOFF.md#recording-access-and-week-long-gap) about existing authorized CAN logs and collection history. The draft is saved and unsent. No new detector experiment or training job is queued.

## Controlled mechanism study completed (2026-09-30)

The [bounded synthetic study](CAN_SYNTHETIC_MECHANISMS.md) completed all 33 predeclared cases, with 23 invented-fixture tests and an independent saved-artifact audit. It reused the existing frozen ROAD timing profile and q99 cutoffs; no training or score-driven tuning occurred. Added-message event hits were 2/6, 1/6, 5/6 and 6/6 at additional rates of 0.25x, 1x, 4x and 16x the benign-fit cadence. Nonmonotonic lower-rate results expose dependence on phase and source condition. Five effective payload changes altered 1,000 rows without changing timing outputs; one planned case had zero mutable rows. Clean false flags were 85/12,285 windows overall, with one prefix above 1%. Native overlap and frame-attributed hits remain distinct.

This closes a development mechanism check, not fresh-data qualification or the independent-session milestone. Keep the timing rule scoped to early arrivals, leave payload-integrity coverage explicitly absent, and continue the advisor recording request. A future payload-aware channel needs its own assumptions and frozen evaluation; more model training is not warranted by this check. The supervised replay boundary is unchanged, and there is no live monitor, CARLA, safety or fleet validation.

## Payload mechanism study completed (2026-09-30)

The [payload invariant baseline](CAN_PAYLOAD_INVARIANTS.md) completed its fixed 39-case CPU study after 25 fixture checks, with source/configuration hashes and an independent saved-artifact review. Thirty cases actually changed payload rows; six planned cases had no mutable rows. Sixteen effective cases added target-frame evidence, nine added a new whole-window alarm, and fourteen changed only varying bits and were missed.

All declared calibration cutoffs were zero with no calibration alarms. The three exposed clean prefixes nevertheless had 16.02%, 62.00% and 91.04% window FPR. That is a completed negative alert-channel result, with exact bit explanations retained for diagnostic work. The supervised replay and original model comparisons are unchanged.

The next evidence gate remains representative recordings with vehicle/bus identity, independent acquisition groups and documented operating context. The advisor draft remains unsent. Signal definitions may support future semantic requirements; another model sweep or outcome-driven exclusion would not repair the missing normal reference or provide fresh confirmation.


## Continuation note, 2026-10-03

This document records its original dated decision or implementation state. The [assistant handoff](ASSISTANT_HANDOFF.md) reconciles the current status: supervised timing integration and the additive attack-bearing engineering check are complete; independent recording qualification remains open. The owner manages advisor correspondence. The omitted email draft is personal correspondence, not a published protocol.
