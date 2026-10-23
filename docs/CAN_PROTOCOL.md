# CAN detector comparison protocol

My main study compares reconstruction-based CAN intrusion detectors on recorded CAN traffic. The question is whether temporal modeling, categorical message identity, and interarrival timing improve detection at a fixed calibration operating point. This is an offline detector study. The CARLA control policy and collision recorder do not supply CAN frames or constitute a deployed IDS.

This document describes protocol version 3 in `cavlab/can_experiment.py`. It specifies the experiment; it does not claim that the full comparison has completed or that a model is effective.

## Fixed comparison

The planned comparison uses five variants, seeds `42`, `43`, and `44`, and 30 epochs per run. Each variant receives the same prepared data and chronological split. I retain the final epoch, with no checkpoint selection or threshold tuning against test attacks.

| Variant | Architecture | Continuous features per frame | Message identity |
| --- | --- | --- | --- |
| `dense` | Dense autoencoder over a flattened 64-frame window | 10: eight payload bytes, DLC, numeric vocabulary code | Standardized vocabulary code |
| `sequence` | GRU autoencoder | Same 10 features as `dense` | Standardized vocabulary code |
| `id` | GRU autoencoder | 9: eight payload bytes and DLC | Learned 16-dimensional categorical embedding |
| `timing` | GRU autoencoder | 12: the `sequence` features plus two timing features | Standardized vocabulary code |
| `combined` | GRU autoencoder | 11: the `id` continuous features plus two timing features | Learned 16-dimensional categorical embedding |

This is a comparison of declared model configurations, not a pure feature-only
ablation. `sequence` already includes numeric CAN-ID code. `id` and `combined`
replace that scalar with an embedding and add a categorical prediction head,
loss, and parameters. `timing` and `combined` add two features, increasing model
input/output width and changing the mean-error weighting of shared features.
Interpret improvements as configuration-level results unless a separate,
capacity- and objective-controlled experiment isolates the mechanism.

The dense network has widths `640 → 128 → 64 → 32 → 64 → 128 → 640`, with ReLU and dropout `0.1` after each hidden layer. Dropout is disabled when scoring. All four GRU variants use a 128-unit encoder, a 64-unit latent projection with `tanh`, and a 128-unit decoder. The latent vector is repeated across all 64 decoder positions. The models are not matched for parameter count; each run records its count.

The default optimizer is Adam with learning rate `0.001`, weight decay `0.00001`, and batch size `256`. Training windows are shuffled each epoch; calibration and test windows retain dataset order. The loader uses zero worker processes. These fixed defaults are not the result of a hyperparameter search. Overrides create a different comparison and remain separate in reporting.

## Data and preprocessing

Preparation follows [DATA_FORMAT.md](DATA_FORMAT.md): each default benign capture is split into contiguous 60% training, 20% calibration, and 20% test ranges by frame count **before windowing**. Attack captures appear only in test. A mixed train/calibration capture is permitted only with explicit positive-window exclusion; every window containing a labeled attack frame is omitted from model fitting and calibration, and the scaler and ID vocabulary use only benign frames. Its timing history resets after positive frames so attack timing does not carry into a later clean window. Windows contain 64 frames, advance 32 frames, and never cross a capture or split boundary. Incomplete trailing windows are omitted. A test window is positive if at least one constituent frame is labeled as an attack.

The ID vocabulary and scaler are fitted on benign training frames only, including the normal-labeled frames of a mixed training segment. Sorted known IDs receive codes `1..N`; an unseen ID maps to `0`. Continuous features use those frames' population mean and standard deviation. A standard deviation below `1e-8` becomes `1`. Features are not clipped, and calibration/test distributions do not refit the scaler or vocabulary.

Timing features are `log1p(dt_bus)` and `log1p(dt_id)`, with intervals in seconds. The first frame and the first appearance of each ID within a segment receive interval zero. History resets at every split boundary. This prevents carrying calibration/test history into training but introduces a known boundary convention.

Car Hacking and ROAD require separate manifests, preparations, vocabularies, scalers, thresholds, and model fits. Repeated seeds on one split do not create independent drives, vehicles, or datasets. ROAD uses capture-elapsed injection intervals combined with the recorded CAN ID and payload mask; its benign captures use whole-file train/calibration/test assignments. See the [ROAD preparation record](ROAD_DATASET.md). ROAD contains one vehicle and its ambient test captures are benign-only, so their false-alert results must be reported separately from negative windows in attack-capture context.

## Loss, anomaly score, and threshold

For `dense`, `sequence`, and `timing`, the per-window anomaly score is mean squared reconstruction error over the selected standardized continuous features. For `id` and `combined`, the score adds `0.2 ×` mean categorical ID cross-entropy over the 64 positions. The categorical head reconstructs ID codes; embedding coordinates are not reconstruction targets. Training minimizes the batch mean of this same score. Attack labels do not enter the loss.

After fitting, the runner scores only benign calibration windows and takes their 99th percentile using NumPy's `method="higher"`. It persists the calibration scores and threshold before evaluating test data. The binary decision is strictly:

```text
alert = score > threshold
```

The nominal calibration target is 1% false positives. Finite sample size and tied scores can make the realized calibration rate lower. This does **not** guarantee a 1% false-positive rate on normal holdout data, other captures, another vehicle, or a live stream. Each seed calibrates its own threshold under the same rule.

## Evaluation populations

| Measure | Population and interpretation |
| --- | --- |
| Calibration FPR | Benign windows used to set the threshold; not a holdout estimate |
| Normal holdout FPR | Test windows from captures whose manifest role is `benign` |
| Aggregate FPR | All negative-labeled test windows, including benign windows inside attack captures |
| Per-family precision, recall, F1 | Windows from captures assigned to that family; these can include injected and benign windows |
| Aggregate precision, recall, F1 | All test windows combined; influenced by the recorded class mix |
| Average precision and PR curves | Rankings of saved scores; not alternative tuned operating points |

Confusion counts (`tp`, `fp`, `tn`, `fn`) accompany rates. A zero denominator produces `null`; an actual zero score remains zero. F1 is `2*tp / (2*tp + fp + fn)`. Overlapping windows are correlated observations, so their count is not a count of independent incidents.

### Episodes and delay

Within each attack capture, consecutive injected-frame timestamps belong to one episode unless the gap is greater than one second. An alert qualifies only if an injected timestamp from that episode falls inside the flagged window's inclusive time interval. Merely overlapping the episode's outer start/end span is insufficient. This corrects the earlier method, which could credit an alert in a benign gap between injections.

The score becomes available at the window's end timestamp. Delay is the earliest qualifying window end minus the first injected timestamp, bounded below at zero. The runner saves all detected-episode delays, their median, the attack-episode count, and the detected count. Summaries also report within-seed delay 95th percentiles. Undetected episodes are excluded from delay statistics, so delay must be read with detection rate. These are capture-time delays, excluding compute, acquisition, and alert-delivery overhead.

False-alert episodes are overlapping or touching flagged-window intervals merged within each benign-role test capture. Their rate divides the count by summed elapsed duration of those benign test captures, including internal timestamp gaps. Benign windows inside attack captures contribute to aggregate window FPR but not this false-alert episode rate.

### Latency

Latency uses the first test window at batch size one, with ten warm-up calls and 100 measured forward calls. CUDA measurements synchronize before and after the call. Median and 95th-percentile milliseconds describe model scoring only. Parsing, feature construction, buffering, transport, and response time are excluded; this is not an end-to-end deployment benchmark.

## Execute a study

Run from the repository using the CAN environment, separate from CARLA's Python environment. The planner prints destinations without creating them:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_can_study --data data/processed/car_hacking --out runs/can/comparison-v1 --device cpu --threads 2
```

Add `--run` to train the five variants sequentially over the three default seeds and write one summary per variant:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_can_study --data data/processed/car_hacking --out runs/can/comparison-v1 --device cpu --threads 2 --run
```

Use a new output directory per study. `--variants dense` runs only the dense reference; that subset is not completion of the five-model comparison. `--device auto` chooses CUDA only when available in the active Python environment. A GPU can reduce training time, but CPU execution is supported.

The executor records settings and progress in `study.json`. An exception stops the study and preserves completed and partial output. Existing studies are not overwritten or automatically resumed. A failed/interrupted child keeps its status and traceback. A process terminated without cleanup can leave a `running` status; that does not prove the process is still alive or that the run completed.

## Per-run evidence

Runs are saved under `<study>/<dataset>/<variant>/seed-<seed>/`.

| Artifact | Contents |
| --- | --- |
| `config.json` | Schema 2; variant, seed, hyperparameters, actual/requested device, threads, determinism, parameter/split counts, library/Python/platform information, paths, timestamps, and provenance |
| `status.json` | `running`, `completed`, `failed`, or `interrupted`; phase, timestamps, progress, and failure details when applicable |
| `train_loss.json` | Mean training loss per epoch, updated after each epoch |
| `model.pt` | Final model state dictionary |
| `calibration_scores.npz` | Calibration scores, labels, captures, families, and time bounds |
| `calibration.json` | Frozen threshold, decision, quantile/method, population size, and realized FPR |
| `test_scores.npz` | Test scores, labels, captures, families, time bounds, and binary flags |
| `metrics.json` | Counts, population-labeled rates, family results, episode measurements, and forward latency |
| `precision_recall.npz` | Aggregate PR points and score thresholds; empty arrays if no positives exist |
| `per_family_pr.npz` | Family names and indexed PR arrays for families with positive windows |
| `failure.txt` | Traceback for a caught failed/interrupted run, when applicable |

The configuration hashes `metadata.json`, `scaler.npz`, `vocabulary.npy`, and every prepared segment, plus records the raw-manifest hash from metadata. It records individual SHA-256 hashes for `can_data.py`, `can_models.py`, `can_experiment.py`, and `can_reporting.py`, and a combined source identity. The protocol dictionary has a canonical JSON hash. The Git revision is supplementary: files can contain uncommitted changes, so preserving the matching source revision or snapshot remains necessary.

The runner seeds Python, NumPy, and PyTorch, records CPU thread count (default two), and requests deterministic PyTorch algorithms. It sets `CUBLAS_WORKSPACE_CONFIG=:4096:8` only if the environment has not already set it. These controls improve repeatability within an environment; they do not establish bitwise equivalence across devices, operating systems, library versions, or hardware. Execution can fail when an operation lacks a supported deterministic implementation.

## Summaries and historical runs

The default summarizer requires completed schema-2 runs and all required nonempty artifacts. It rejects duplicate seeds and differences in variant, hyperparameters, device, library versions, thread/determinism settings, data/source/protocol identities, split sizes, metric definitions, or evaluated populations. It validates the protocol hash against its saved contents. It checks artifact presence and recorded identities; it does not reproduce checkpoint predictions or re-audit raw provenance.

```powershell
.\.venv\Scripts\python.exe -m cavlab.can_experiment summarize --runs runs/can/comparison-v1/car_hacking/dense --out runs/reports/comparison-v1-dense
```

Each metric has a mean, sample standard deviation, number of seeds with a defined value, and individual seed values. One seed has no sample standard deviation. Exposure is not summed across seeds as if the captures were new evidence. JSON, CSV, and Markdown go to a new output directory. Compare variants using separate summaries; the summarizer refuses to average different models together.

Historical development runs require `--allow-legacy` and receive the label `legacy_not_fully_verifiable`. They predate full provenance, saved calibration scores, and completion tracking. They retain historical metrics, including the previous episode method, and cannot be mixed with protocol-2 runs. Even a complete three-seed comparison measures variability on one fixed split; independent dataset and drive-level evidence remain separate requirements.

## Current dataset limitations

The Car Hacking manifest removes documented shared tails after long gaps in attack captures; see [CAPTURE_AUDIT.md](CAPTURE_AUDIT.md). This removes a specific recording artifact without showing that all remaining timing differences reflect attacks rather than capture conditions. Timing and combined variants need particular care when interpreting improvements.

The current normal test segment spans about 101.29 seconds (`0.02814` hours). False-alert episodes per hour therefore extrapolate from a short observation period: one additional episode changes that rate substantially. Report the count and exposure alongside the rate. Longer benign drives and independent captures are needed before estimating an operational false-alert burden.
