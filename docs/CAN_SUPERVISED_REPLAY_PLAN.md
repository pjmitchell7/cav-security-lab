# Supervised passive CAN replay: implementation contract v1

Decision date: 2026-09-30. Status: implemented; bounded acceptance and adapter/replay evidence completed. See [implementation and limits](CAN_SUPERVISED_REPLAY.md). Source inspected at HEAD `6431985eb43f03727ae0ca7bfe8df2c85b8c4693` with substantial pre-existing uncommitted work. This plan does not alter detector weights, thresholds, historical results, or the frozen CAN-MIRGU protocol.

## Purpose and acceptance boundary

The next engineering question is whether recorded CAN observation can continue to account for its work when scoring stalls, processing falls behind, or evidence writing fails. A detector that returns no answer must never quietly produce a healthy negative. This milestone supplies failure/recovery evidence for that processing boundary. Detection effectiveness still needs separate, independently documented clean/attack sessions.

V1 operates on bounded prefixes of trusted local, hash-verified recorded files. It uses the existing neural bundle's 64-frame/32-hop contract as the first real scorer, following deterministic synthetic scorers for fault fixtures. The dense model is a continuity reference for the existing replay, not a newly selected best detector. CPU execution is sufficient. CAN-MIRGU's per-ID rule is not a drop-in adapter: it has different gap, eligibility, and fixed-row window semantics. Adding it requires a later explicit adapter contract.

Completion means synthetic acceptance and one bounded paired replay pass have reconciled source rows, windows, results, and delivered evidence under the contract below. It does not mean useful attack detection, live acquisition, hard real-time execution, total-process memory isolation, or vehicle safety has been established.

## Existing implementation and design choices

| Source finding | Decision and reason |
| --- | --- |
| `CANMonitor.ingest` invokes its scorer synchronously and measures lateness after return. Its single-owner `poll_health` cannot supervise a blocked callback. | Put scoring in one spawned process; the parent owns deadlines and lifecycle. A timed-out future or a thread cannot terminate an executing callback. |
| Timing is calculated across accepted arrivals before overlapping windows are scored. `BundleScorer` consumes a complete immutable window and does not retain inter-window timing. | Parent owns validation, timing history, and window assembly. Restarting the scorer alone preserves valid source history. |
| `can_replay` labels its current mutable window after synchronous completion and assumes ordered results when counting covered frames. | Give every opportunity immutable row/window identity before enqueueing, and join labels later by those rows. |
| Current replay writes evidence inline and stores every latency sample in lists. | Use a separately supervised writer and bounded summary accumulators. Blocked storage must not block scorer supervision. |
| Existing neural replay resets on wall-clock ingestion silence. A queued replay can deliberately stop reading. | Offline pauses are `replay_paused`, not observed bus silence. Keep source-time gaps separate from parent progress and result age. |
| `can_bundle._source_hashes` pins monitor, replay, feature, model, and bundle code. | Preserve old bundles. Review parity and export a fresh bundle after relevant changes; never bypass hash/version checks. Include newly extracted feature dependencies in the new source map. |

The older `dense42-monitor-hires-20260923` manifest was inspected: five of six runtime source hashes match current files; `can_data.py` differs. All six Git blobs at HEAD `6431985eb43f03727ae0ca7bfe8df2c85b8c4693` match the bundle's runtime source map exactly, providing a recoverable source reference without reverting the working tree. Its saved runtime requires PyTorch `2.14.0+cpu` and NumPy `2.5.3`; the current `.venv` actually reports Python `3.12.6`, PyTorch `2.14.0+cu130`, and NumPy `2.5.3`. The PyTorch build differs. Loading the model was not attempted in this planning pass. Locate or reconstruct a separate compatible environment and investigate the feature change before accepting a candidate export; never relax validation to conceal a mismatch. Synthetic supervisor work can proceed independently.

## Components and ownership

```text
Verified recorded source -> parent validator / timing / window assembler
                                      |
                           bounded window-job queue
                                      |
                        one supervised scorer process
                                      |
                       parent result and coverage ledger
                                      |
                        bounded evidence credits/buffer
                                      |
                         supervised writer process
                                      |
                    flushed record ACKs / final completion
```

The parent is the sole owner of source position, continuity epochs, candidate IDs, outcome counters, queue policy, clocks, and worker generations. The queue holds complete scoring jobs, not hardware receive frames. A dropped job represents lost scoring coverage; it is not a claim that a CAN frame was lost on a physical bus.

Extract a label-free `WindowAssembler` shared by the existing synchronous monitor and the new supervisor. Preserve `Frame`, `ObservedFrame`, the synchronous public API, and existing monitor behavior. The assembler owns numeric validation, immutable payload copying, source order, 64/32 windowing, source-gap/history-capacity resets, and timing features. The synchronous wrapper retains its current observer-silence policy; the recorded supervisor deliberately uses only source continuity for assembly. Keep this distinction in the manifest and parity cases.

The scorer process owns model import, artifact loading, feature construction, and inference. It receives no dataset labels, annotation files, raw capture paths, or evidence-output handles. Import/load itself is supervised. The writer owns all run-time evidence/status/final-summary file operations. Neither child spawns descendants or makes vehicle-control calls. These are trusted cooperating processes with availability isolation, not an operating-system security sandbox.

## Transport and lifecycle

Use `multiprocessing.get_context("spawn")` and a fresh private loopback connection for each child generation. Parent binds `127.0.0.1` on an ephemeral port, passes an unpredictable generation token through spawn arguments, authenticates a bounded `HELLO`, and closes the listener after the expected peer connects. A startup deadline covers connection, authentication, import, and readiness. Tokens must never appear in run artifacts or exception text. This is local IPC; it provides no protection from a compromised same-user host.

Parent socket I/O uses nonblocking `send`/`recv` through `selectors.DefaultSelector`, with explicit partial-send offsets and capped length-prefixed messages. JSON rejects duplicate keys, nonfinite constants, wrong types, oversized strings/arrays, unexpected fields, and unsupported versions. No pickle messages, parent `sendall`, blocking exact-length read, or unbounded drain loop. Cap accepted pending peers and per-turn I/O work. Close incomplete/invalid connections and fail that generation. Frame bytes and decoded objects both need size limits.

Only one scorer request may be active, including partial transmission. Start its hard deadline before transmitting the first byte. Replies must match run ID, worker generation, window ID, and request ID. A duplicate, wrong-generation, unknown, or post-terminal reply cannot update a score or denominator; record a bounded protocol diagnostic and fail the run. Malformed runtime protocol replies are terminal faults, not restart candidates. A scorer timeout, exit, or callback/invalid-score failure may consume the one permitted restart. Worker-reported computation duration is optional local elapsed time, never a substitute for parent timing.

The parent attempts graceful stop when possible, then termination and finite reaping. Advance these as event-loop states with nonblocking exit checks, not a multi-second blocking join. No replacement starts before confirmed predecessor exit. Fresh generation means fresh transport and token. Restart at most once per run; a second scorer fault ends the run with partial evidence. A killed/hard-timed-out active job is terminal `unavailable`; never retry that same window. Cancel queued jobs explicitly as `discarded_worker_restart`, pause the source cursor during replacement startup, then continue with newly formed windows after recovery. Source history stays intact when all arrivals were still observed. Loading/hash/protocol errors fail startup instead of entering a restart loop. The writer is not automatically restarted.

If a child cannot be reaped within the declared attempt budget, stop recovery and report its PID/state as unresolved. No successful-cleanup claim follows from merely calling terminate. Parent or operating-system failure, blocking source-file access, and filesystem failure can prevent graceful cleanup; missing completion evidence then remains incomplete.

Python's documented cancellation, process termination, socket, and selector behavior supports these choices: [executor shutdown](https://docs.python.org/3.12/library/concurrent.futures.html#concurrent.futures.Executor.shutdown), [process lifecycle](https://docs.python.org/3.12/library/multiprocessing.html#multiprocessing.Process.terminate), [sockets](https://docs.python.org/3.12/library/socket.html), [Windows selector support](https://docs.python.org/3.12/library/selectors.html). Implementation must verify the chosen transport on the actual Windows runtime.

## Identity, outcomes, and coverage

`SourceRef = (run_id, source_sha256, capture_id)`. Rows are original zero-based source ordinals. Each reset increments a continuity epoch. Each complete eligible window gets a monotonically increasing `window_id`, immutable original-row support, and parent `ready_at` before admission decisions. Equal timestamps never identify a row. Worker generation is independent of continuity epoch.

The v1 assembler forms windows from contiguous accepted original rows; rejection or declared source discontinuity resets the window. Save `[first_row, after_last_row)` plus epoch and assert exactly 64 contiguous rows. If an adapter cannot satisfy that rule, reject it rather than silently broadening the support. Original source rows remain the basis for later label lookup and unique-frame coverage.

Every generated opportunity has exactly one terminal category:

| Category | Definition |
| --- | --- |
| `timely_finite` | Valid complete result received within the soft age budget measured from window readiness. |
| `delayed_finite` | Valid result received after the soft age budget but before hard timeout; retain score and strict threshold comparison. |
| `discarded` | No dispatch: queue overflow/expiry, worker restart, run shutdown, or terminal run failure. Save the specific reason. |
| `unavailable` | Dispatched work has no usable result: hard timeout, process exit, exception, malformed/nonfinite/negative score, or protocol failure. |

No result has `model_alarm=false` unless a valid finite score exists. Exactly `score > frozen_threshold` means an alarm; equality does not. Result events, health observations, lifecycle events, and source-reset records have separate types. Repeating health status cannot create another inference.

At all times, generated opportunities equal terminal opportunities plus queued plus active. At finalization, queued and active are zero, and all terminal categories reconcile exactly. Count queue-rejected jobs in generated opportunities. Keep explicitly unread selected rows separate when a run ends early.

Frame accounting: selected rows = consumed + unread; consumed = accepted + rejected in v1, because there is no transport frame-drop layer. Keep accepted-but-not-yet-windowed rows and incomplete tails visible. A later source adapter with real missing-row evidence must add its own loss/continuity contract.

Post-run coverage is the union of original row supports, separately for any finite result, timely finite result, and writer-acknowledged finite results. ACKed discarded/unavailable records establish evidence completeness, not scored-frame coverage. Overlapping windows never double-count frames. Streaming counters remain bounded; exact final unions use fixed-size bitsets under the declared frame cap. Recorded readiness/dispatch/result times can support offline exact result-latency summaries. ACK receipt happens after its original event was written, so v1 reports ACK-age count/max and explicitly approximate fixed-bin histograms from parent counters; do not invent exact ACK quantiles from event rows.

Labels enter only the parent evidence/reporting path after each terminal outcome, from immutable row supports. Report model confusion over finite results separately from unavailable/discarded positives. Unconditional attack-window recall uses all generated positive opportunities, including those lost before admission. This denominator is not the complete dataset's frozen evaluation window set. Also report selected/consumed/unread rows and unique frame coverage, so resets, tails, or early stop cannot disappear. Delivery-deadline recall uses only positive decisions acknowledged within its separate bench deadline; misses have null delay. Omit event-recall claims unless a separate label/event contract is supplied.

## Replay modes and clocks

Default `backpressured` replay waits for queue and evidence capacity, servicing lifecycle and result I/O while the source cursor is paused. The pause does not reset source timing. Queue expiry and faults can still produce explicit losses; this mode does not promise universal scoring success.

Optional `paced_stress` follows recorded interarrival spacing divided by a recorded replay-speed factor. When the window queue is full, discard the newest complete scoring opportunity and retain its terminal evidence. Continue timing from all consumed source frames. Record producer scheduling lateness and capped catch-up work; this same-process reader does not emulate an independent hardware arrival stream or prove acquisition capacity. Stop reading if evidence credits are exhausted, even in stress mode, and report the resulting pause. No infinite sequence of unlogged drops is allowed.

Use parent `perf_counter` for readiness, admission, dispatch, complete reply receipt, and ACK receipt. Keep recorded source timestamps separate. Report queue wait, parent worker round trip, readiness-to-result age, and readiness-to-flush-ACK age separately. Parent observed receipt before checking timeout at the same loop turn is acceptable only if the recorded receipt timestamp is at or below the deadline; equality is timely. A worker finish timestamp cannot rescue a reply received after irrevocable timeout.

## Evidence capacity and completion

Reserve evidence credits before generating an opportunity, including a job that will be discarded. Reserve both a slot and the maximum terminal-record byte allowance for each outstanding opportunity, against retained-memory and remaining-output budgets. Credits include serialized records, queued/partly transmitted bytes, and sent-but-unacknowledged records. Lifecycle/finalization records have separate bounded slot and byte reserves. Emit transitions and bounded periodic summaries; coalesce repeated health observations instead of adding a record every event-loop turn. A diagnostic counter cannot create unbounded reason keys or retain arbitrary exception text. If credits are exhausted, stop consuming source data while servicing the supervisor; a writer timeout/error ends the run.

The writer accepts sequential records, writes complete JSONL lines, flushes, and ACKs the highest contiguous sequence. The parent releases credits only on newly acknowledged, completely transmitted records of the right generation. Duplicate cumulative ACKs release nothing; regression, excess sequence, and wrong-generation ACKs fail the run. A partial transmission is not a fully sent record. The no-progress timer runs only while a record or finalization obligation awaits ACK, never against a healthy idle writer. A flush ACK is not a power-loss durability promise. Track produced, acknowledged, and undelivered record counts and sequence bounds. Known source-row counts, window outcomes, and evidence-sequence continuity must reconcile before successful close.

After confirmed scorer exit, writer finalization receives the reconciled summary/config/input hashes and parent counters, flushes and syncs the event file, closes it, writes final summaries/checksums, and publishes `completion.json` last. That marker means artifact commit only; it cannot prove later ACK receipt or writer exit. The parent declares operational success only after the matching final ACK and confirmed clean writer exit, then emits a structured final record and integer CLI exit code. The acceptance/replay runner captures that result in a separate launcher receipt. Artifact-only inspection must report writer/supervisor shutdown as unverified if the launcher receipt is missing.

A later read-only verifier checks the artifact marker, complete-line event count/hash, immutable configuration, and reconciliation equations; the stronger operational-completion check also requires matching run identity, final supervisor record, integer successful launcher exit, and confirmed child exits. If a writer publishes the marker and then hangs, artifact consistency can pass while operational completion fails. A partial final line, missing artifact marker, source/hash change, or lost terminal evidence makes artifact completion fail. Storage failure may prevent a persistent failure message or launcher receipt; stdout and absent/invalid evidence must state the unresolved status.

Use bounded counters/histograms for progress, not the existing unbounded per-frame latency lists. Files grow only up to the explicit evidence byte budget. Preserve partial output in its unique new directory; no automatic resume of a partially acknowledged processing run in v1. Model generations can recover within a run, but replaying a stopped run starts a new artifact directory.

## Initial bench settings and hard limits

These are engineering test settings chosen for observable behavior, not deployment or safety requirements. Record exact settings in every run; changing them creates a new run identity.

| Setting | Initial value / limit |
| --- | --- |
| Detector window / hop | 64 / 32, fixed for real neural bundle adapter |
| Source gap / timing history | Preserve adapter's existing 1 s gap example and maximum 4,096 identifier entries; strict greater-than gap reset |
| Pending score jobs / active jobs | 32 / 1; configurable pending capacity 1..254 |
| Soft result age / hard request timeout | 50 ms from readiness / 500 ms from dispatch start |
| Queued job maximum age | 250 ms from readiness; expired jobs are never dispatched |
| Parent loop service target | 10 ms; record violations, do not claim a scheduling guarantee |
| Work per turn | At most 128 source rows and a fixed capped number of protocol messages before servicing timers |
| Child startup timeout | 30 s per child, including load; no data admission before both READY |
| Graceful stop / terminate-reap attempts | 1 s / 2 s per child; deadline expiry means failure or unresolved cleanup |
| Scorer restarts / writer restarts | At most 1 / 0 per run |
| Evidence window credits / lifecycle reserve | 256 / 32, covering pending outcomes and unacknowledged records; validate capacity exceeds pending jobs + active job; reserve worst-case bytes too |
| Writer no-progress timeout / delivery age target | 2 s / 250 ms; distinct from model-score age |
| Encoded protocol frame | Maximum 64 KiB body; exact per-message schema and bounded decoded fields |
| Per-capture input / capture count | At most 2,000,000 rows / 64 captures, one capture processed at a time |
| Evidence output budget | 256 MiB per run, including reserved terminal bytes plus 4 MiB final-summary/lifecycle headroom; halt explicitly if required evidence cannot fit |

Cap CPU inference threads at the recorded explicit choice, initially two. Limits bound retained application records and protocol buffers; model/native allocations and OS resources still require measurement. Begin paired demonstrations with a small fixed prefix, not the maximum budget.

## Implementation sequence and acceptance

1. Extract and test the shared assembler. Preserve existing synchronous monitor tests and add parity on source ties, gap/reset boundaries, invalid input, history-capacity reset, overlapping windows, and features calculated before the current window. Verify that deliberate replay pauses leave source features unchanged.
2. Implement pure identity/outcome/evidence-credit ledgers and strict bounded message framing. Use injected clocks for exact soft/hard equality, expired queue entries, duplicate/out-of-order/obsolete replies, and label/coverage reconciliation. Establish bounded work per loop turn.
3. Implement spawned scorer and writer lifecycle using deterministic fixture workers. Exercise a real indefinitely blocked scorer, blocked writer, startup stall, mid-frame disconnect, oversized/malformed response, queue overload, and failed reaping path. Test duplicate/regressive/excess ACKs, idle-writer silence, and a writer that commits artifacts then hangs before clean exit. Put real-process tests under an outer timeout with cleanup; do not rely solely on mocks or an indefinitely blocking join.
4. Add CLI, fresh-output manifests, backpressured mode, then paced stress. Produce a concise report showing scored, delayed, discarded, unavailable, unique frame coverage, ACK age, source pauses, and faults. Demonstrate positive exposure during complete scorer outage stays in unconditional denominators. Test EOF, cancellation with queued/active work, partial evidence lines, and output budget exhaustion.
5. Verify bundle rejection on changed/missing files and unsupported runtime, without deserializing mismatched weights. Reconstruct an isolated historical-compatible reference from source snapshots or Git blobs only when every relevant source hash matches the old bundle. Investigate the current feature-source mismatch. Export a provisional current-runtime candidate from the same completed run into a fresh directory, preserve all original artifacts, and compare feature vectors and scores for identical immutable windows in the two environments. Mark the candidate accepted only after parity passes. If the historical source/runtime cannot be reconstructed, report the parity blocker and do not substitute agreement between two current adapters as historical proof. Synthetic supervisor acceptance remains independent of that blocker.
6. Run one bounded synchronous-versus-supervised replay on identical fixed recorded prefixes and a compatible CPU environment. First require no-fault source/window identity and deterministic decision parity; record numeric score differences explicitly. Separately run declared fault/stress fixtures. Do not tune thresholds, train models, or present this engineering replay as a new detection benchmark.

Suggested files: `cavlab/can_windowing.py` for shared assembly, `cavlab/can_supervision.py` for ledger/lifecycle, `cavlab/can_worker.py` for spawned entrypoints and bounded transport, and `cavlab/can_supervised_replay.py` for recorded orchestration/CLI. Keep worker entry modules free of heavy model imports until after HELLO. Focused test modules mirror contracts and fault scenarios, not every function. Extend bundle source pinning for actual transitive inference dependencies. Keep old output formats readable and add a distinct versioned schema for new reports.

Review involved separate process/lifecycle and coverage/evidence reviewers using the actual source. Their main contributions were avoiding blocking IPC/queue shutdown, distinguishing window loss from frame loss, preserving labels by original row identity, separating replay pauses from bus silence, and isolating the evidence writer. Agreement is design review, not empirical assurance. No implementation, new training, real-data replay, or test execution occurred in this planning pass.


## Implementation record (2026-09-30)

The planning statements above describe the design checkpoint. The implemented boundary passed 113 focused acceptance checks in a separate CPU runtime, an exact 635-window historical adapter comparison, and one installed supervised replay. That replay returned 503 finite matching scores and recorded 132 queue expirations; all 635 opportunities and 640 evidence records reconciled, with clean child exits verified by the external launcher. No detector weights or thresholds were changed.

Capture summaries are streamed as bounded lifecycle records and acknowledged before finalization, allowing the 64-capture limit without an oversized FINAL message. The 4 MiB lifecycle/final headroom includes a separate 512 KiB final-artifact reservation. Completion, delivery-clock scope, runtime dependencies, and remaining limits are documented in [the implementation guide](CAN_SUPERVISED_REPLAY.md).
