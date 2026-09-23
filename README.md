# CAN Bus Security Research

I study how message identity, timing, and temporal context affect benign-only CAN intrusion detection. The main comparison is a dense autoencoder and four configurations of one GRU autoencoder, with a common data split and a threshold frozen on benign calibration traffic.

The project follows **Evaluating the Effects of Message Identity, Timing, and Temporal Context in Benign-Only CAN Bus Intrusion Detection**. My [corrected class-project baseline](https://github.com/pjmitchell7/can-bus-ids) remains the historical reference; its evaluation protocol differs from the thesis protocol here.

## Current work

- Car Hacking captures are prepared with training-only scaling and vocabulary, chronological benign splits, frame-level labels, and documented capture-end cutoffs.
- The dense model and four GRU configurations are implemented. A completed run is an experiment, not evidence that the detector is useful.
- [Saved-score analysis](docs/CAN_DIAGNOSTICS.md) explains the ten-epoch development baseline's near-zero DoS/Gear recall without retuning on test labels.
- The runner preserves configuration and source/data hashes, freezes calibration before test evaluation, records execution state, and exports per-family evidence.
- The [30-epoch dense baseline](docs/BASELINE_30_EPOCH.md) is complete for seeds 42, 43, and 44. Mean window recall is 99.06% for Fuzzy and 59.10% for RPM, but only 0.03% for DoS and 0.06% for Gear.
- The [first 30-epoch sequence run](docs/SEQUENCE_FIRST_RUN.md) is complete for seed 42 and still misses all DoS windows and almost all Gear windows. Eleven of the fifteen principal fits and independent ROAD preparation remain outstanding.

The current system evaluates CAN captures offline. No production vehicle deployment or live detector-to-CARLA connection is implemented.

## Security engineering track

Alongside the fixed model comparison, I am building a passive recorded-frame monitor with separate model decisions, training-vocabulary coverage, and processing health. A malformed frame, incomplete window, unfamiliar ID, or unavailable scorer must remain visible in the evidence. Alerts do not issue vehicle commands.

- [Security engineering plan](docs/SECURITY_ENGINEERING.md): scope, threat assumptions, separate error and timing requirements, and evidence still needed.
- [Passive replay](docs/CAN_REPLAY.md): package a completed model and replay recorded prefixes through the monitoring boundary.
- [Recorded replay results](docs/MONITOR_REPLAY_RESULTS.md): 997,775 frames processed with distinct model decisions, coverage warnings and monitor state.
- [Monitor contract](docs/CAN_MONITOR.md): bounded state, health events, and integration limits.
- [Research claims](docs/RESEARCH_CLAIMS.md): what current results support and what remains unproven.

The replay is a research tool. Live-bus integration, fault-path verification, independent capture evaluation, and a vehicle-specific response policy remain separate milestones.

## Research comparison

| Configuration | Sequence processing | Categorical ID | Bus and per-ID timing |
| --- | --- | --- | --- |
| `dense` | Flattened dense reference | Numeric code | No |
| `sequence` | GRU | Numeric code | No |
| `id` | GRU | Embedding + categorical prediction | No |
| `timing` | GRU | Numeric code | Yes |
| `combined` | GRU | Embedding + categorical prediction | Yes |

The primary outcome is **per-attack window recall at a threshold calibrated to a 1% benign false-positive target**. I also report held-out benign FPR, precision, F1, precision-recall curves, false-alert episodes per hour, episode detection and delay, seed variability, and batch-one forward-pass latency. The holdout FPR is measured, not forced to equal the calibration target.

Dense-to-GRU comparisons change architecture. Within-GRU results compare the declared configurations: the ID variants change both representation and the categorical prediction objective, so an improvement cannot be attributed to the embedding alone. ROAD will be trained and calibrated separately; it is a replication across datasets, not a transfer claim.

## Environment and data

The CAN pipeline uses Python 3.12, NumPy, and PyTorch. From this repository in PowerShell:

```powershell
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements-can.txt
```

The local environment is already installed. Its current PyTorch build uses CPU; a GPU is optional for the dense model and useful for the larger GRU study. Each run records the actual software versions, device and thread count.

Prepare a dataset once, into a new directory:

```powershell
& .\.venv\Scripts\python.exe -m cavlab.can_experiment prepare --manifest examples/car_hacking_manifest.json --out data/processed/car_hacking
```

`data/processed/car_hacking` is already populated on my laptop. Preparation refuses a nonempty output. Keep source captures and generated data out of Git. See [Data format](docs/DATA_FORMAT.md), [Capture audit](docs/CAPTURE_AUDIT.md), and the [frozen comparison protocol](docs/CAN_PROTOCOL.md).

## Run a comparison

Preview the full 15-run plan without starting training:

```powershell
& .\.venv\Scripts\python.exe -B -m scripts.run_frozen_can_study --data data/processed/car_hacking --out runs/can/comparison-01
```

Add `--run` to execute it. Use `--variants sequence id timing combined` to run only the four GRU variants. The [source-snapshot launcher](docs/CAN_FROZEN_STUDY.md) copies the implementation before loading it and writes the child study beneath `results/`. A new study directory is required; existing evidence is never overwritten. Each child run saves its exact settings and status. The study stops on failure and preserves partial results. This new launcher has been source-reviewed; execution verification remains outstanding.

A single configuration can also run directly:

```powershell
& .\.venv\Scripts\python.exe -m cavlab.can_experiment run --data data/processed/car_hacking --variant dense --seeds 42 43 44 --epochs 30 --device cpu --threads 2 --out runs/can/dense-01
& .\.venv\Scripts\python.exe -m cavlab.can_experiment summarize --runs runs/can/dense-01/car_hacking/dense --out runs/analysis/dense-01-summary
```

Summaries require completed runs with matching data, source, protocol and training settings. They report mean, sample standard deviation and the number of defined values. `--allow-legacy` explicitly permits a labeled summary of old development outputs; it cannot make their provenance complete.

For failure analysis using existing scores:

```powershell
& .\.venv\Scripts\python.exe -m cavlab.can_diagnostics --run runs/dev/can10/car_hacking/dense/seed-42 --data data/processed/car_hacking --out runs/analysis/dense10-review
```

## Desktop workspace

The existing **CAVLAB Sim Control** shortcut opens the CAN research workspace. **CAN experiments** creates recipes and commands; **Evidence** reads saved results. Training begins when I run a generated command in PowerShell. The interface uses a separate Python 3.7 environment so the optional simulator controls can share the same window.

[Workspace guide](docs/RESEARCH_WORKSPACE.md) · [CARLA companion guide](docs/CARLA_GUIDE.md) · [Collision measurements](docs/COLLISION_RESEARCH.md)

## Interpreting the evidence

The existing benign recording is short and supplies all three benign splits. Overlapping windows and repeated random seeds do not create independent drives. False-alert rates should be read with their observed exposure, and timing features may reflect differences between capture environments. The diagnostic findings motivate the predeclared comparisons; they are not a reason to select a threshold against held-out attacks.

Raw data, weights and detailed run artifacts remain local under `data/` and `runs/`. Documentation retains the methods and measured findings needed to interpret them.

## References

- [Corrected baseline repository](https://github.com/pjmitchell7/can-bus-ids)
- [HCRL Car-Hacking Dataset](https://ocslab.hksecurity.net/Datasets/car-hacking-dataset)
- [ROAD dataset description](https://doi.org/10.1371/journal.pone.0296879)
