# ROAD CAN result cases

I reviewed four examples on September 24, 2026: a detected attack window, a missed attack, a benign false alarm, and a controlled monitor fault. The examples make the saved scores easier to interpret; they are not a new performance estimate or a vehicle test. I selected them after reviewing the completed comparison, so treat them as explanations of specific records rather than an unbiased sample.

## What the model sees

The comparison uses 64-frame windows, advances by 32 frames, and flags when a reconstruction score is strictly greater than the threshold selected from benign calibration windows. The score is not a probability. ROAD attack labels require both an injection-time match and the declared CAN identifier and payload pattern. A positive label records an annotated CAN pattern; it does not verify a physical vehicle effect.

The runs are from source base revision `6431985eb43f03727ae0ca7bfe8df2c85b8c4693`. The launcher's source manifest records verified copies and unchanged source hashes during the study. The project worktree had uncommitted edits at review time, so the base revision alone does not identify the exact executed files; use the source and dataset hashes in the run configurations and `source_manifest.json`. Run artifacts and prepared dataset files remain in local `runs/` and `data/` directories.

## 1. Combined model flags a labeled speedometer attack

Capture: `max_speedometer_attack_2`; combined GRU, seed 42.

The manifest labels one injection interval from 16.009225 to 47.408246 seconds. The first matching labeled frame arrived at 16.016323 seconds with CAN ID `0x0D0` and payload `7a44046077ff7200`, matching the manifest's fixed payload byte. The first flagged positive window spanned 16.069798–16.098979 seconds. It contained two labeled injection frames; its score was 1.717033 against a frozen threshold of 1.495433. The score therefore became available about 82.7 ms after the first labeled injected frame.

This is evidence that this model configuration crossed its threshold during this annotated event. It does not establish that it inferred a speedometer change or that a vehicle response was affected.

## 2. Dense model misses that same attack

The dense model, seed 42, saw the same capture and the same 2,445 positive windows. None crossed its threshold of 0.938075; the highest score among them was 0.903151. It therefore missed this single labeled episode under the study's event rule. The miss repeated in all three dense seeds: zero flagged positive windows out of 2,445 in each run. The combined model flagged 224, 161, and 105 positive windows for seeds 42, 43, and 44 respectively.

This paired example shows a real difference between the configurations on one recorded event. It does not show which configuration generalizes better beyond this capture set.

## 3. Combined model flags a benign road window

Capture: `ambient_highway_street_driving_long`; combined GRU, seed 42.

At 1.692155–1.713468 seconds, a 64-frame window from the normal road-driving capture scored 1.514001, just above the 1.495433 threshold. All 64 frames were labeled benign, and every CAN ID in the window was present in the training vocabulary. The most frequent IDs were `0xFFF` (4 frames), `0x5E1` (3), and `0x00E`, `0x033`, `0x0A7`, and `0x0D0` (2 each).

The capture is described as parking-lot, city-street, and highway driving. Its metadata does not identify the specific maneuver at this timestamp, so I cannot attribute the score to a particular event or signal. This is a false alarm on in-vocabulary traffic; the saved evidence does not explain its cause.

## 4. Controlled scorer-failure example

The recorded monitor replay had zero scorer errors, deadline misses, resets, and stale events. I therefore used a separate, deliberate fault injection to illustrate the monitor's exception path. I fed the first 64 recorded frames from `ambient_highway_street_driving_long.test.npy` into `CANMonitor` with a scorer callback that raises `RuntimeError`. The input contained no attack labels; the monitor received only timestamp, CAN ID, DLC, and payload. I used a 1.0 score threshold, 1.0-second source-gap limit, 10-second stale limit, 5-second callback budget, and the 106 training IDs as the known-ID set. With the default 64-frame window, the callback ran when the 64th frame arrived, about 22.1 ms into the capture.

The resulting event had `status=fault`, `reason=scorer_error:RuntimeError`, `score=null`, and `model_alarm=null`; `scoring_errors` became 1 and `deadline_misses` remained 0. No CAN transmission or vehicle action occurred. This demonstrates one immediate callback-exception path. It does not test a callback that hangs, later recovery, repeated failures, process supervision, event delivery, or the full range of monitor fault and reset behavior.

## Evidence and limits

The examples come from the completed 15-run study, with three seeds per variant and frozen thresholds. The attack and false-alarm cases use saved `test_scores.npz` windows and their run `metrics.json`; the input frame and capture annotations are in the prepared ROAD files and `examples/road_manifest.json`. The controlled monitor example is a one-off execution of `cavlab.can_monitor` on recorded frames with a deliberately failing callback. The previous [recorded monitor replay report](MONITOR_REPLAY_RESULTS.md) describes ordinary inference and unknown-ID coverage; its zero fault counters are not fault-path evidence.

All ROAD recordings are from one vehicle. The three benign test captures cover about 78 minutes per seed, and repeated seeds reuse those captures. The attack episode rule accepts any flagged window containing at least one injected frame; one hit does not mean the full attack was recognized. No case here connects CAN scores to CARLA, a live bus, physical vehicle behavior, or a protective response.
