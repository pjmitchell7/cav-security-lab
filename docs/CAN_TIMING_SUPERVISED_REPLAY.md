# Supervised timing replay

## Purpose and stopping point

Connect the existing per-ID early-arrival rule to the passive supervised replay boundary without changing its meaning. This is an engineering integration check on already inspected ROAD recordings. It does not replace the request for independently documented recordings, or establish detector usefulness. No new model is fitted and no threshold is tuned.

## Frozen behavior

- Complete windows contain 64 original rows, advance by 32, and start at capture row zero. Windows retain their alignment across recording gaps.
- A bus timestamp gap strictly greater than 1 second clears predecessor history before the next arrival. Exactly 1 second is not a reset. A gap just before a window's first row is not counted as crossing that window.
- A first observation has no usable same-ID interval. A genuine timestamp tie has a predecessor, is eligible for supported IDs, and scores 1. These states stay distinct.
- Supported eligible arrivals score `max(0, 1 - same_ID_interval / fitted_median)`. A window takes the maximum and retains every tied maximum ID. Only scores strictly greater than the frozen cutoff alarm.
- Unsupported and semantically excluded IDs remain visible. All IDs enter predecessor history. The cap is 4,096 distinct IDs per capture, including across gaps; reaching it fails closed without eviction or rebaselining.
- The parent annotates each consumed original row before dispatch. Scoring drops and worker restarts do not reset source history. The timing child scores annotated windows without labels, capture paths or fitting.
- Float-second profiles and canonical classical-CAN prepared rows are accepted. Integer-tick profiles are refused; the adapter does not silently change timestamp arithmetic.

## Decisions, coverage and health

The inherited four terminal categories remain timely finite, delayed finite, discarded and unavailable. A healthy completed window with no eligible arrivals uses unavailable with reason `no_eligible_arrivals`, null score and null alarm, a separate accepted-response timestamp, and healthy scorer state. It does not cause a restart and does not count as a negative classification. Processing faults use different reasons and health states.

Each terminal window stores 64 row evidence tuples containing original index, timestamp, ID, eligibility flags, gap flag, same-ID interval and fitted reference. Whole-window finite support and the union of eligible scored arrivals are reported separately. A partially covered finite window does not mean every message was inspected by the timing rule.

The scorer and evidence writer run in separate processes with bounded queues, transport, credits and deadlines. A hung scorer has at most one replacement. A failed writer cannot establish operational completion. Timing records reserve at least 16,384 bytes; transport remains limited to 65,536-byte bodies. Profiles have separate 1 MiB/4,096-ID file bounds. Offline verification retains saved row evidence and is not the live memory bound.

## Acceptance before recorded parity

Focused invented fixtures cover native alignment, gaps, first/tie eligibility, inventory capacity, null results, malformed replies, hang/reap/recovery, queue loss, writer failure, label isolation, evidence bounds and saved-evidence contradictions. Selected unchanged generic tests protect the inherited lifecycle. Their source and test hashes must match before any recorded parity check.

The fixed engineering sample is the first 4,096 prepared rows from the three exposed clean test captures and the first three attack test captures in alphabetical capture order. Selection is independent of observed scores and prefix attack labels. Six prefixes give 24,576 rows and 762 native opportunities. Some attack-capture prefixes may contain no attacks; this is not an attack-effectiveness benchmark. Backpressured mode uses one pending slot, 50 ms soft age, 500 ms scorer deadline and 5 s pending age. These are bench settings, not deployment requirements. Any losses remain counted and are not backfilled.

Reuse the ROAD v2 `filler_excluded_float` profile and its existing q99 cutoff `0.9370691548971514`. The historical calibration used 62,387 windows and reported 623 false alerts. That calibration observation is not a guarantee on held-out traffic. Copies carry source references and hashes. The old dense bundle, runtime modules and historical reports remain unchanged.

## Reproduction

From the repository in PowerShell, with the CPU replay environment:

```powershell
.\.venv-can-replay-cpu\Scripts\python.exe -B -m scripts.check_can_timing_replay_acceptance --out runs\reports\timing-replay-acceptance-NEW
.\.venv-can-replay-cpu\Scripts\python.exe -B -m scripts.check_can_timing_replay_parity --plan runs\bundles\road-timing-supervised-v1-20260930\capture-plan.json --profile runs\bundles\road-timing-supervised-v1-20260930\profile.json --gate runs\reports\timing-replay-acceptance-NEW --out runs\reports\timing-native-parity-NEW.json
.\.venv-can-replay-cpu\Scripts\python.exe -B -m scripts.run_supervised_can_timing_replay --plan runs\bundles\road-timing-supervised-v1-20260930\capture-plan.json --profile runs\bundles\road-timing-supervised-v1-20260930\profile.json --calibration runs\bundles\road-timing-supervised-v1-20260930\calibration.json --out runs\replay\road-timing-supervised-NEW
.\.venv-can-replay-cpu\Scripts\python.exe -B -m scripts.check_can_timing_replay_parity --plan runs\bundles\road-timing-supervised-v1-20260930\capture-plan.json --profile runs\bundles\road-timing-supervised-v1-20260930\profile.json --gate runs\reports\timing-replay-acceptance-NEW --replay runs\replay\road-timing-supervised-NEW --launcher runs\replay\road-timing-supervised-NEW.launcher.json --out runs\reports\timing-supervised-parity-NEW.json
```

Use fresh output names. Verification reconciles native opportunities, saved predecessor arithmetic, coverage, score/max-ID attribution, reset evidence, eligible row unions, artifact hashes and launcher/child shutdown. The parity check additionally binds evidence to prepared source rows and joins labels only after scoring. Reported clocks describe offline bench processing, not collection-to-alert latency on a live bus. No vehicle commands are sent, and no CARLA, hardware or vehicle-safety validation is claimed.

## Measured completion

The corrected installed run completed on 2026-10-01T03:57:55.447225+00:00 (UTC; local study label September 30). All 136 focused fixtures and selected generic regressions passed before recorded parity. The source stayed unchanged during the gate, and its child exited 0 without timeout. The 80 timing-specific checks include isolated mutation tests that deliberately bypass the generic checksum gate to exercise timing obligations; those isolated checks do not establish complete artifact acceptance. Full artifact checks are separate.

Direct native parity matched every selected row's flags and usable predecessor interval, and every window's score, coverage and maximum-ID attribution. The installed supervised replay matched all 762 returned windows. No queued or active jobs remained; all 768 evidence events were acknowledged, and the supervisor, scorer and writer exited 0 without forced termination.

| Capture | Selected rows | Exact finite windows | Unique eligible scored arrivals | Positive windows |
| --- | ---: | ---: | ---: | ---: |
| ambient_dyno_drive_benign_anomaly | 4,096 | 127 | 3734 | 0 |
| ambient_highway_street_driving_diagnostics | 4,096 | 127 | 3732 | 0 |
| ambient_highway_street_driving_long | 4,096 | 127 | 3735 | 0 |
| correlated_signal_attack_1 | 4,096 | 127 | 3730 | 0 |
| correlated_signal_attack_1_masquerade | 4,096 | 127 | 3730 | 0 |
| correlated_signal_attack_2 | 4,096 | 127 | 3733 | 0 |

Totals: 24,576 rows in finite window supports, 22,394 eligible scored arrivals, 762 timely finite windows, zero delayed windows, zero processing losses, zero scorer restarts, and zero healthy-ineligible windows in these prefixes. Healthy-ineligible behavior is covered by the invented fixtures. All selected prefix labels and alarms were zero, including prefixes taken from attack captures. Attack recall is therefore undefined here; these prefixes provide no attack-effectiveness evidence. Shared real/masquerade prefixes and overlapping windows are not independent samples. Timing-only rules still miss payload-only manipulations.

Parent-clock ready-to-result mean was 12.575 ms and maximum 23.698 ms versus the fixed 50 ms bench soft age. Mean worker round trip was 8.257 ms; it includes IPC and parent service. Mean ready-to-writer-ACK age was 22.040 ms. These are different scopes from model arithmetic or collection-to-alert latency. The parent reported 7.780 s of backpressure pauses and a maximum loop-service interval of 1.284 s. All timely results in a throttled offline replay do not establish that an unpausable live bus can meet deadlines. File hashes and startup also contribute to the 10.700 s supervisor wall time. The largest saved terminal line was 6,690 bytes within the 16,384-byte reservation.

An independent source/evidence review found and corrected a verifier-only edge case: an unsupported ID may have a valid fitted median of zero. The first successful replay used no such profile IDs and remains preserved, along with its 135-check gate and parity proof. The correction added one fixture, followed by the 136-check gate and a fresh replay under the corrected source hashes. The data, cutoff and deadlines stayed identical. Neither original artifacts nor historical results were rewritten.

Source repository: `cav-security-lab`, HEAD `6431985eb43f03727ae0ca7bfe8df2c85b8c4693`. The implementation and substantial pre-existing edits are uncommitted; HEAD alone does not identify the evaluated source. The gate and replay save exact source/test/script hashes. Existing runtime modules and the dense bundle were preserved. No commit, push, training, GPU work, hardware access, CARLA change, or additional advisor email occurred.

Local evidence: [fixture gate](../runs/reports/can-timing-replay-acceptance-v2-20260930/tests.json), [fixture launcher](../runs/reports/can-timing-replay-acceptance-v2-20260930/launcher.json), [native parity](../runs/reports/can-timing-native-parity-v2-20260930.json), [installed parity](../runs/reports/can-timing-supervised-parity-v2-20260930.json), [replay summary](../runs/replay/road-timing-supervised-v1-20260930-fixed1/summary.json), [external shutdown receipt](../runs/replay/road-timing-supervised-v1-20260930-fixed1.launcher.json), and [installation/repair receipts](../runs/reports/timing-replay-installation-20260930/repair-v2.json). Generated runs are ignored by Git and these evidence links refer to the local checkout.

This milestone is complete. Fresh, independently documented recordings remain the next detection-evaluation need. A clean-only response can support a separately frozen false-alert/coverage study, but cannot establish attack recall. Keep the intake packet ready while awaiting the existing advisor request; do not treat another exposed-data sweep as filling that evidence gap.

## Attack-bearing follow-up (2026-10-03)

The additive [attack-bearing replay acceptance](CAN_ATTACK_BEARING_REPLAY.md) replayed the same three alphabetical attack captures in full alongside the original clean controls. All 7,567 windows matched the frozen timing rule, including 4,851 positive windows; there were no processing losses or restarts. The rule alarmed on 16 positive windows and missed 4,835. Three episode overlaps did not establish maximum-score attribution to labeled attack frames. The report defines ties, denominators, label alignment, reproducible commands and limits. This is engineering evidence on previously inspected data; the independent-recording need remains open.
