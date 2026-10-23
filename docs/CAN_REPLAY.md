# Passive CAN inference replay

This workflow sends recorded frames through a completed model and a separate monitoring boundary. The model keeps its original weights, training vocabulary, scaling, and strict calibrated threshold. Ground-truth labels enter the evidence writer only after the monitor returns. This is an offline research demonstration, with no CAN transmitter or vehicle command.

The [monitor contract](CAN_MONITOR.md) describes input validation, bounded timing history, unknown-ID coverage, and health events. The [engineering plan](SECURITY_ENGINEERING.md) tracks evidence still needed for real systems.

## Local artifact bundle

From the repository's Python 3.12 environment:

```powershell
& .\.venv\Scripts\python.exe -m cavlab.can_bundle --run runs/can/baseline-20260922/car_hacking/dense/seed-42 --data data/processed/car_hacking --out runs/bundles/dense42-monitor-01
```

The exporter requires a completed schema-2 run, agreement between calibration and evaluation thresholds, and every prepared input to match the training-time hash. It copies the weights, run configuration, calibration, vocabulary and scaler into a new directory. Its manifest pins each file and the local inference implementation. Existing directories are rejected.

Loading checks those hashes before using the saved bytes, requires the recorded NumPy and PyTorch versions, loads CPU weights with `weights_only=True`, checks parameter finiteness, and uses evaluation mode. It accepts the fixed 64-frame, 32-hop feature contract. Runtime source changes require reviewing and exporting a new bundle.

These are consistency checks for trusted local research artifacts. The manifest is not signed; someone who replaces both artifacts and their reference hashes can bypass that consistency check. The original training run did not record a checkpoint checksum at creation, so packaging pins the checkpoint present at export rather than independently proving its training history. The inference adapter is separate code and still needs regression and feature-parity verification.

## Recorded-frame experiment

```powershell
& .\.venv\Scripts\python.exe -m cavlab.can_replay --bundle runs/bundles/dense42-monitor-01 --data data/processed/car_hacking --monitor-config examples/monitor_replay.json --captures normal dos fuzzy gear rpm --max-frames 200000 --threads 2 --out runs/replay/dense42-monitor-01
```

Each selected test segment starts at row zero, with its own reset history, and consumes at most the stated frame budget. Prefixes are selected independently of attack labels. The adapter reconstructs bus/per-ID timing from accepted frames; it does not read the prepared timing columns. The model's input contains no labels. Captures and complete prepared inputs are checked against training hashes before and after replay.

`examples/monitor_replay.json` contains demonstration settings: a one-second recorded gap limit, a 250 ms observer freshness limit, a 50 ms scorer callback budget, and capacity for 4,096 ID histories. **These are explicit bench settings, not vehicle safety requirements or validated deployment deadlines.** Changing them creates a different replay and is recorded in its report.

Frames are processed as fast as the local process can consume them. There is no real-time pacing, bus adapter, acquisition queue, frame-loss counter, or hardware isolation. The monitor checks callback duration after it returns; it cannot preempt a stuck model. A future live monitor needs independent supervision, bounded acquisition, and a justified vehicle-specific response policy.

## Read the evidence

The output contains:

- `summary.md`: readable capture-by-capture results and limitations.
- `summary.json`: exact settings, input identities, state counts, model confusion counts, latency distributions and frames without a finite window score.
- `events.jsonl`: scored windows, faults, resets and other non-warmup events, with post-score labels. Ordinary warmup/hop arrivals are counted but omitted from the event file.
- `status.json`: running, completed, failed or interrupted. Incomplete output is preserved on failure.

Interpret the three channels separately:

| Channel | Meaning |
| --- | --- |
| `model_alarm` | `true` or `false` only when a finite score exists; `null` means no score. |
| `coverage` and `unknown_id_frames` | Whether IDs in the current window were present in the training vocabulary. Novelty does not prove intrusion. |
| `status` and `reason` | Warmup, alert, no alert, degraded, stale or fault under the declared observer policy. No alert does not establish traffic safety. |

Model confusion counts include finite scores that arrived late or had coverage warnings, so they describe the model separately from healthy monitor availability. Prefix metrics do not replace the complete frozen-threshold evaluation. Frames outside a scored window remain visibly unscored, including an incomplete tail.

Processing latency covers the observer call; scorer latency includes feature construction and model execution inside its callback. Neither includes hardware acquisition, input-row conversion, event serialization or transport. Total wall time includes replay setup, hash checks and event writing. Concurrent training or laptop activity affects these observations. No number here is an end-to-end vehicle response guarantee.

## Verification status

Source review and recorded-data replay are separate from failure-path testing. Nine deterministic unit tests now exercise selected input, reset, stale, scorer-fault, deadline, coverage, and recovery cases; see the [test file](../tests/test_can_monitor.py). Overload, stalled-worker, artifact-corruption, concurrency, and live-bus tests remain unperformed. Successful replay does not establish those properties.
