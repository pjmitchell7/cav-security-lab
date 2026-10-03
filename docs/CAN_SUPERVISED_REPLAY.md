# Supervised passive CAN replay

Implemented and checked on September 30, 2026, in `cav-security-lab`. Source HEAD was `6431985eb43f03727ae0ca7bfe8df2c85b8c4693`; this milestone and substantial earlier work remain uncommitted. No commit or push was made.

## What this adds and why

The original monitor called the model synchronously. A deadline checked after return could report a slow callback, but could not supervise one that never returned. The new replay puts scoring in a spawned process and keeps source history, deadlines, and accounting in the parent. A separate spawned writer prevents a stalled evidence sink from sharing the scorer's lifecycle.

Every generated 64-frame window has one terminal outcome, original row support, and a continuity epoch. A delayed score remains a delayed score. A discarded or unavailable window has no model decision and stays in the exposure denominator. Classification and processing health are separate; no alert issues a vehicle command.

```text
Verified recorded frames
        -> parent validation, timing history, 64-frame/32-hop windows
        -> bounded queue -> one supervised scorer
        -> parent result/coverage ledger
        -> bounded evidence credits -> supervised writer
        -> flushed record acknowledgments and artifact commit
        -> external launcher receipt confirms process completion
```

| Component | Responsibility |
| --- | --- |
| `cavlab/can_windowing.py` | Shared, label-free validation and window assembly; preserves synchronous monitor behavior. |
| `cavlab/can_supervision.py` | Bounded jobs, terminal outcomes, evidence credits, fixed-bin clocks, and exact row unions. |
| `cavlab/can_peer.py`, `can_worker.py` | Spawned child lifecycle and bounded nonblocking parent transport over authenticated local loopback JSON. |
| `cavlab/can_supervised_replay.py` | Source cursor, scorer/writer supervision, recovery, original-row label join after scoring, and final accounting. |
| `cavlab/can_replay_verify.py` | Read-only artifact reconciliation; optional external receipt establishes operational completion. |
| `scripts/run_supervised_can_replay.py` | Independent launcher, finite outer deadline, bounded failure details, and shutdown receipt outside the run directory. |

The scorer receives immutable windows without attack labels. The parent attaches saved labels after terminal outcomes using original rows. Restarting scoring does not erase observed traffic history. Recorded-source pauses do not become fabricated CAN silence. The default source adapter is the prepared Car Hacking frame format; this is not a live socket, hardware-CAN, or CARLA adapter.

## Bench limits and outcome meanings

These are declared example settings, not validated deployment requirements.

| Setting | Default |
| --- | --- |
| Complete pending jobs / active request | 32 / 1 |
| Timely result age / active hard timeout | 50 ms from readiness / 500 ms from dispatch before transmission |
| Queued maximum age | 250 ms; expire before dispatch and retain the lost opportunity |
| Child startup / writer no-progress | 30 s / 2 s while evidence or finalization is owed |
| Scorer restarts | At most one, only after confirmed prior exit; no retry of lost active work |
| Evidence credits | 256 window records, 32 lifecycle records, with worst-case byte reservations |
| Source/capture caps | 2,000,000 selected rows each; at most 64 captures |
| Evidence output | 256 MiB including lifecycle/final headroom and 512 KiB final-artifact reservation |
| CPU model threads | 2 |

| Outcome | Meaning |
| --- | --- |
| `timely_finite` | Finite score received within the soft readiness age. |
| `delayed_finite` | Usable score received after the soft age but before the active hard timeout. |
| `discarded` | Window never dispatched, for example queue expiration, overload, or restart cancellation. Score and alarm are null. |
| `unavailable` | Dispatched work produced no usable score. Score and alarm are null. |

`backpressured` pauses source consumption when bounded capacity is exhausted; it can still expire jobs by age. `paced_stress` uses source-relative pacing and can drop newest complete jobs. Neither mode claims that a physical CAN frame was lost. The parent records source rows, windows, finite/timely coverage, unread rows, losses, and evidence separately.

The writer acknowledges complete flushed JSONL lines. Acknowledged discarded/unavailable records prove loss reporting, not successful scoring. A flush acknowledgment is not a power-loss durability guarantee. The verifier recomputes event counts, identities, outcomes, finite confusion, threshold decisions, unconditional generated-window recall, and row unions. ACK ages, delivery-deadline timing, pause durations, and loop/worker histograms remain parent-reported; it checks delivery numerator bounds without independently reconstructing ACK timing.

## Verified evidence

All [113 focused acceptance checks](../runs/reports/supervised-can-acceptance-installed-20260930/tests.json) passed with zero failures, errors, or skips. The external test launcher exited 0 without timeout. Selected fixtures cover malformed protocol/artifacts, finite/nonfinite results, blocked/failed children, overload, restart limits, writer stalls, budget exhaustion, capture resets, and maximum capture count. These fixtures are bounded cases, not exhaustive assurance.

The [historical adapter comparison](../runs/reports/supervised-can-parity-20260930/parity.json) used the first 4,096 rows of each `normal`, `dos`, `fuzzy`, `gear`, and `rpm` test capture. It compared 127 windows per capture, 635 total, in separate historical/current workers. Original rows, timing, all 12 standardized features, the dense model's 10 selected features, vocabulary codes, scores, and threshold decisions matched exactly. Maximum score difference was 0; decision disagreements were 0. Both workers exited 0. Model weights, scaling, vocabulary, calibration bytes, and the threshold `0.9944676160812378` were unchanged.

The historical six-file runtime package was reconstructed from hash-matching Git blobs at the stated HEAD, without reverting the working tree. Its [snapshot](../runs/reports/supervised-can-historical-source-20260930/snapshot.json) remains available. Adapter agreement does not establish parity with training-time prepared timing. Observer wall-silence resets were suppressed for this bounded recorded comparison.

The installed [supervised replay](../runs/replay/supervised-dense42-20260930/summary.md) consumed 20,480 rows, generated 635 opportunities, and committed 640 evidence records. All records were acknowledged. The [launcher receipt](../runs/replay/supervised-dense42-20260930.launcher.json) and read-only verifier confirmed clean scorer/writer exits and operational completion.

| Installed replay outcome | Count |
| --- | --- |
| Timely finite | 8 |
| Delayed finite | 495 |
| Queue-expired before dispatch | 132 |
| Unavailable after dispatch | 0 |
| Pending / active at completion | 0 / 0 |

All 503 returned scores and decisions matched the synchronous candidate exactly, and all 635 original window spans matched. The 132 expired windows had null scores/alarms. See [the saved score/accounting check](../runs/reports/supervised-can-installed-check-20260930/score-comparison.json). There were 272 generated positive windows; the report keeps lost positive windows in denominators. This selected-prefix run is not a fresh detection benchmark and does not improve the dense detector's known misses.

Parent-run elapsed time was 12.949 s; external-launcher elapsed time was 16.732 s. Neither is per-frame latency or end-to-end vehicle latency. Only 8 windows met the example 50 ms soft age; queue expiration occurred despite backpressure. Completion establishes accounting and clean shutdown, not full scoring coverage, timely service, or a deployment throughput requirement. Scheduling-dependent counts can change on another run.

The final bundle manifest SHA-256 is `183d7620e4345de43bb0f2527970125a5843bcb48c13a00601e6fd6f14aef253`; its copied parity report SHA-256 is `de8e89bac69fd9b43529c1a88129563dc15248f8093186398999d24fc3d877d3`. The manifest pins 11 runtime files. Current bundles require a matching parity acceptance sidecar before ordinary loading. Historical bundles and first development artifacts were preserved. These hashes check trusted local consistency; the bundle is not signed.

## Run and inspect

Run these commands from the project root in PowerShell. Use a new output name every time; v1 does not resume partial evidence runs.

```powershell
.\.venv-can-replay-cpu\Scripts\python.exe -m scripts.run_supervised_can_replay --bundle runs\bundles\dense42-supervised-20260930 --data data\processed\car_hacking --captures normal dos fuzzy gear rpm --max-frames 4096 --threads 2 --out runs\replay\supervised-dense42-next
```

Read `summary.md` for outcomes and coverage, `events.jsonl` for original-row evidence, and the sibling `.launcher.json` for process completion. A `completion.json` artifact marker alone cannot prove writer exit. To perform the stronger read-only verification:

```powershell
.\.venv-can-replay-cpu\Scripts\python.exe -c "from cavlab.can_replay_verify import verify_artifacts; print(verify_artifacts('runs/replay/supervised-dense42-next', 'runs/replay/supervised-dense42-next.launcher.json'))"
```

The acceptance suite can be repeated with a fresh report path:

```powershell
.\.venv-can-replay-cpu\Scripts\python.exe -m scripts.check_supervised_can_acceptance --out runs\reports\supervised-can-acceptance-next
```

The runtime actually used was Python 3.12.6, PyTorch 2.14.0+cpu, and NumPy 2.5.3. The new CPU environment leaves the GPU environment unchanged. It shares other installed dependencies through a `.pth` reference to `.venv`; this is not a fully portable dependency lock. The bundle loader checks actual Torch/NumPy versions and source hashes. Changing pinned runtime code requires a fresh export and parity review; do not patch historical manifests or relax validation. `allow_provisional=True` is used only by the explicit comparison helper, not by the supervised replay.

The historical comparison can be reproduced with fresh output and the preserved package:

```powershell
.\.venv-can-replay-cpu\Scripts\python.exe -m scripts.check_can_replay_parity --reference-package runs\reports\supervised-can-historical-source-20260930 --candidate-package . --old-bundle runs\bundles\dense42-monitor-hires-20260923 --candidate-bundle runs\bundles\dense42-supervised-20260930 --data data\processed\car_hacking --captures normal dos fuzzy gear rpm --max-frames 4096 --out runs\reports\supervised-can-parity-next
```

## Limits and next decision

This milestone supplies exploratory offline availability/accounting evidence on previously inspected recorded prefixes and synthetic fixtures. There was no new training, CAN-MIRGU rescoring, CARLA connection, live hardware, vehicle-safety, fleet-wide, or end-to-end validation. Trusted process separation is not an OS security sandbox. Application record bounds exclude native/model/OS allocations; parent or OS failure and blocking local source access remain failure modes.

Keep engineering reliability and detector effectiveness separate. The next research decision is acquisition of independently documented clean/attack sessions under comparable conditions, followed by a small frozen comparison with session/lineage grouping and explicit missed/false-alert burden. Before adapting the CAN-MIRGU timing rule to this supervisor, specify its gap, eligibility, fixed-row support, and event semantics. Queue/deadline optimization needs an observation/delivery requirement before it becomes a deployment claim.
