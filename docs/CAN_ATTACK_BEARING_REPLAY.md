# Attack-bearing timing replay acceptance

Completed 2026-10-03 UTC. **Engineering acceptance passed:** 7,567 original windows matched the offline timing rule exactly, including 4,851 positive windows. There were no lost or duplicated windows, delayed results, unavailable scores, or scorer restarts. The detector alarmed on only 16 positive windows and missed 4,835. Correct replay preserves that weakness; it does not establish useful attack detection.

## Detector and frozen scope

The detector is the existing **per-ID early-arrival timing rule**, not the timing GRU or a reconstruction model. It uses the ROAD v2 `filler_excluded_float` benign-fitted profile. An eligible arrival scores `max(0, 1 - same_ID_interval / fitted_median)`. A complete 64-frame window takes the **maximum** eligible arrival score; windows advance by 32 original rows from capture row zero. This is not mean-loss aggregation or evidence of an averaging-dilution mechanism. No eligible arrivals means a null decision, not a healthy negative.

The historical benign q99 cutoff remains **0.9370691548971514**, with a strict `score > cutoff` decision. Profile, calibration, ID support/exclusions, float-second timestamp arithmetic, >1-second predecessor resets, queues, deadlines, replay speed and backpressure policy were unchanged. Scoring children receive observations without labels; labels are joined afterward.

The plan was saved before this extension inspected labels or evaluated scores. It keeps the historical first three Python-alphabetical attack names: `correlated_signal_attack_1`, `correlated_signal_attack_1_masquerade`, and `correlated_signal_attack_2`. The only selection change is replaying those three captures completely. The original three 4,096-row ambient prefixes remain clean controls. No capture or interval was chosen because it alarmed. These are already exposed ROAD development recordings; the masquerade file is derived from its original and is not independent confirmation.

The original attack prefixes were genuinely before the labeled injections. Their first positive rows are 21,991, 21,991, and 16,342 respectively, all beyond row 4,095. Thus the previous zero-positive check resulted from prefix selection, not unknown labels silently becoming benign.

The original captures contain fabrication/injection patterns; their added arrivals can affect timing. The derived masquerade preserves the annotated payload pattern while removing corresponding legitimate traffic, so a timing change cannot be assumed. This timing rule has no payload-integrity channel. This run does not isolate why individual attacks were missed or prove that a timing perturbation is caused by injection.

## Alignment and acceptance

The additive [checker](../scripts/check_can_attack_replay.py) independently recomputes frame labels from the manifest: inclusive capture-elapsed injection interval **and** CAN-ID/fixed-payload pattern match. Wildcards remain wildcards. Every selected prepared label agrees; malformed/nonbinary window labels are errors. Hand-checkable fixtures exercise onset/offset inclusion, wrong ID/payload, wildcard ID, rows 0/31/32/63/64/95, incomplete tails, unknown labels, missing/duplicate/reordered windows, null decisions, and maximum-frame attribution.

The historical 136-check runtime gate matched all 26 runtime/test/script hashes before native parity. The new eight-fixture gate passed before supervised replay. The applicable 136-check suite was also rerun for the final handoff. Native/replay parity uses zero tolerance for the timing rule's score, decision, original row/ID/timestamp, usable predecessor interval, eligibility, coverage and tied maximum IDs. The independent audit additionally checks every original window label, complete decision sequence and alarm transition. DLC/payload determine annotation matches; they are not timing-scorer features.

Every expected complete window must appear once and in original capture/row order, including any discarded or unavailable outcome. Source history starts at row zero, with no warmup deletion or attack-centered crop. The last 14, 8 and 25 rows of the three attack captures do not form another complete 64/32 window; those 47 tail rows remain reported rather than creating partial windows. Lost attack opportunities would stay in the unconditional recall denominator. This run had none.

## Measured results

| Population/capture | Selected rows | Complete windows | Positive windows | Positive-window alarms | Missed positive windows | Negative-window alarms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Three ambient clean prefixes | 12,288 | 381 | 0 | 0 | 0 | 0/381 |
| `correlated_signal_attack_1` | 81,262 | 2,538 | 1,625 | 2 | 1,623 | 0/913 |
| `correlated_signal_attack_1_masquerade` | 79,176 | 2,473 | 1,560 | 2 | 1,558 | 0/913 |
| `correlated_signal_attack_2` | 69,657 | 2,175 | 1,666 | 12 | 1,654 | 0/509 |
| Total | 242,383 | 7,567 | 4,851 | 16 | 4,835 | 0/2,716 |

Unconditional positive-window recall is **16/4,851 (0.330%)**. Its denominator is every original complete window containing at least one matching positive frame, including any unscored window. The three clean prefixes have **0/381** alarms; the separate negative background inside attack captures has **0/2,335**. These short clean controls cannot establish representative benign FPR. The combined negative count is not another clean-driving population.

All 7,567 outcomes were timely finite. The launcher verified clean operational completion and 7,573 acknowledged evidence events: 7,567 window outcomes plus six capture summaries. **Sixteen window alarms are not sixteen delivered operator notifications.** The bench reported 73.418 seconds wall time and 70.361 seconds of backpressure pauses. Timely results from a throttled offline source do not establish live-bus deadlines.

## Episode overlap and maximum-frame labels

Each predeclared metadata injection interval is an episode. A hit requires a finite alarm on an original window containing a matching positive frame from that interval. First-alert delay is that window's recorded **end** time minus the declared onset, not the earliest row time or an independently measured delivery latency. A missed interval has a null delay. All three intervals had an overlap alarm:

| Capture | Interval onset/offset (elapsed seconds) | Positive-frame count | Overlap-alarm windows | First-alert delay (seconds) | Windows with an attack-labeled maximum-score frame |
| --- | --- | ---: | ---: | ---: | ---: |
| Original 1 | 9.191851 / 30.050109 | 2,086 | 2 | 0.285403 | 0 |
| Masquerade 1 | 9.191851 / 30.050109 | 2,086 | 2 | 0.284384 | 0 |
| Original 2 | 6.830477 / 28.225908 | 2,139 | 12 | 6.846420 | 0 |

The `target_attributed_window_hits` field in the machine report means **current maximum-score source-frame label attribution**. A matching positive frame must be eligible and its reconstructed arrival score must exactly equal the window maximum. Every tied maximum is retained; any attack-labeled frame in that tied set counts once for its window. Sharing an ID with a benign maximum frame is insufficient. Two alarm windows included target ID `0x6E0` among their maximum IDs, but neither had an attack-labeled frame producing the maximum score. The other maximum-ID window memberships were ID 961 (four), ID 1533 (four), and ID 37 (six).

This is not causal attribution. A current benign-labeled frame's interval also depends on its previous same-ID arrival, whose label is not classified by this audit. Injection may alter legitimate-message timing. A labeled maximum frame would likewise not establish physical effects, sender trust or ECU compromise. The supported finding is that the same misses and alarm decisions survived replay without measured transport failures, not that their mechanism has been isolated.

## Evidence and reproduction

Local ignored evidence is preserved separately from earlier runs:

- [Frozen plan](../runs/bundles/road-attack-replay-v1-20261003/capture-plan.json).
- [Eight-fixture receipt](../runs/reports/can-attack-replay-v1-20261003/boundary-tests-v2.json) and [log](../runs/reports/can-attack-replay-v1-20261003/boundary-tests-v2.log).
- [Native parity](../runs/reports/can-attack-replay-v1-20261003/native-parity.json), [supervised parity](../runs/reports/can-attack-replay-v1-20261003/supervised-parity.json), and [independent acceptance](../runs/reports/can-attack-replay-v1-20261003/acceptance.json).
- [Replay summary](../runs/replay/road-attack-supervised-v1-20261003/summary.json) and [external shutdown receipt](../runs/replay/road-attack-supervised-v1-20261003.launcher.json).
- [Final runtime regression gate](../runs/reports/can-attack-replay-v1-20261003/regression-gate/tests.json).

| Artifact | SHA-256 |
| --- | --- |
| Frozen plan | `d7da8bf0f8bdb4362a1c61cafbf667b7a442fe9961bca7352ceadad35310e03a` |
| Historical profile | `af458a48661d2541eccbf053a0087f5684a63e1b410b5da3eed95bfc7c719794` |
| Historical calibration | `02a617ae32ad52f22a9338a748967465f7691244e3d0dbfd3e4a3929b215a458` |
| Audit script | `e97b11bd0b82649ee250e6d5fdaa7a93dd5c67eb173d36e26d0a9d3647d6ff1e` |
| Eight-fixture test source | `93234552b62c7a97a91c9d34d65f7a8c74170e3c755bfd0f16b74f91d3364014` |
| Independent acceptance JSON | `3ab70fcff0103d0124a5a023d459e60d943976ef5e2eeb73a160c1036246b803` |

From this checkout, use new output names; scripts refuse to overwrite completed plan/parity/audit/replay outputs. The installed CPU environment is reused; no installation or GPU training is required. The plan binds absolute local source paths and hashes, so this is a local reproduction recipe rather than a portable dataset distribution.

```powershell
$py = '.\.venv-can-replay-cpu\Scripts\python.exe'
$report = 'runs\reports\can-attack-replay-NEW'
$plan = 'runs\bundles\road-attack-replay-NEW\capture-plan.json'
$replay = 'runs\replay\road-attack-supervised-NEW'
$profile = 'runs\bundles\road-timing-supervised-v1-20260930\profile.json'
$calibration = 'runs\bundles\road-timing-supervised-v1-20260930\calibration.json'
$gate = "$report\regression-gate"

& $py -B -m unittest tests.test_can_attack_replay -v
& $py -B -m scripts.check_can_attack_replay freeze --out $plan
& $py -B -m scripts.check_can_timing_replay_acceptance --out $gate
& $py -B -m scripts.check_can_timing_replay_parity --plan $plan --profile $profile --gate $gate --out "$report\native-parity.json"
& $py -B -m scripts.run_supervised_can_timing_replay --timeout-s 600 --plan $plan --profile $profile --calibration $calibration --out $replay
& $py -B -m scripts.check_can_timing_replay_parity --plan $plan --profile $profile --gate $gate --replay $replay --launcher "$replay.launcher.json" --out "$report\supervised-parity.json"
& $py -B -m scripts.check_can_attack_replay audit --plan $plan --replay $replay --launcher "$replay.launcher.json" --parity "$report\supervised-parity.json" --out "$report\acceptance.json"
```

Stop if any command exits nonzero; do not reuse a stale report as evidence. The actual recorded run used the unchanged matching historical 136-check gate before scoring, plus the eight new fixtures. The fresh runtime regression gate is a final verification, not a retroactive change to the historical run. All listed stages were executed; broader unrelated project suites were not run.

## Limits and next proposal

This closes a bounded engineering-coverage gap on exposed data. It supplies no fresh validation, independent-session confirmation, representative alert budget, live CAN, CARLA, safety or fleet-transfer result. There was no training, cutoff tuning, architecture change, new recording acquisition or advisor communication. Earlier results and extensive unrelated worktree changes were preserved; all 26 historical runtime/test/script hashes still match.

A useful next proposal is a compact saved-trace audit of all 16 positive-window alarms and deterministically selected misses: identify both same-ID interval endpoints and their source labels, all tied maxima, support flags, deltas and margins to the frozen cutoff. That could select one testable mechanism hypothesis. It was not performed in this task, and any subsequent hypothesis test needs its own frozen scope. The [recording intake](CAN_RECORDING_INTAKE.md) remains the route to stronger independent evidence.
