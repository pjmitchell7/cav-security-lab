# Capture manifests and prepared CAN data

I keep dataset selection and label provenance in a JSON manifest. Preparation reads one dataset at a time and writes fixed arrays, a training-only scaler and vocabulary, and metadata. The model and evaluation choices are in [CAN_PROTOCOL.md](CAN_PROTOCOL.md).

## Manifest fields

A manifest needs a nonempty `dataset` name and a nonempty `captures` list. Each capture has a unique filename-safe `id` (`A–Z`, `a–z`, digits, `_`, `-`), a source `path`, a `format`, and a `role`. I also specify `family` explicitly; the reader otherwise uses `normal`.

Paths are resolved relative to the manifest. Roles are `benign` or `attack`. Preparation rejects duplicate resolved source paths and identical file content within a manifest. This detects exact duplicate inputs; it cannot prove that distinct files contain no overlapping capture excerpts. That requires reviewing dataset provenance.

The [Car Hacking manifest](../examples/car_hacking_manifest.json) assigns separate families to DoS, Fuzzy, Gear, and RPM. A family identifies the recording group for reporting; it is not an input feature or learned attack classification label.

| Format | Input | Labels |
| --- | --- | --- |
| `hcrl` | Timestamp, hexadecimal CAN ID, DLC, payload bytes, optional final T/R flag | Attack-role captures require T/R on every row. Benign captures may omit it; any T-labeled row in a benign capture is rejected. |
| `canonical` | Header-based CSV with `timestamp,can_id,dlc,data0,...,data7,label` | `T`, `1`, `TRUE`, `ATTACK` mean attack. `R`, `0`, `FALSE`, `NORMAL` mean benign. Values are case-insensitive; every row requires an explicit label. |
| `candump` | Classic `(timestamp) interface ID#PAYLOAD` lines | Inclusive manifest `attack_intervals` supply labels. Attack-role candump files require nonempty verified intervals. |

HCRL payload fields may contain exactly DLC bytes or eight padded bytes. The reader validates supplied bytes, retains the first DLC bytes, and zero-pads the stored representation to eight bytes. A header beginning with `timestamp` is permitted.

Canonical CSV requires the `timestamp`, `can_id`, `dlc`, and `label` headers. Every byte from `data0` through `data<DLC-1>` must be present and nonempty on each row. Missing, empty, or malformed required bytes are rejected, as are blank labels. Only the first DLC bytes are used; the stored remainder is zero-padded. This validation was tightened after the thirty-epoch dense baseline; that baseline used existing HCRL preparations and is unchanged.

CAN IDs and payload bytes are hexadecimal. A decimal-looking ID such as `123` means `0x123`. IDs must fit `0x000` through `0x1FFFFFFF`; bytes must fit `00` through `FF`. DLC is restricted to `0..8`, so this is classical CAN, not CAN FD. The candump reader accepts the data-frame form above and rejects unsupported lines that require separate conversion.

Timestamps must be finite seconds on the source clock and nondecreasing within each retained capture. Equal timestamps are allowed. Preparation rejects backward timestamps, malformed labels, benign captures containing attack labels, and attack captures without any retained attack label.

## Intervals and cutoffs

For candump, `attack_intervals` contains `[start_timestamp, end_timestamp]` pairs on the same clock as the file. Endpoints are inclusive and finite, with end not before start. Intervals label every frame within their bounds; they are only as specific as the ground truth supplied. ROAD intervals need to be derived and checked against ROAD metadata before being used as injection labels.

`end_time_s` is an optional inclusive cutoff. The reader stops when a timestamp exceeds it. I choose cutoffs from documented recording behavior and preserve the manifest with the study. Car Hacking cutoffs and their reasoning are in [CAPTURE_AUDIT.md](CAPTURE_AUDIT.md). Raw-source hashes cover the entire original file; prepared segment ranges describe retained data.

## Split before windowing

Each benign capture is divided by frame count into contiguous ranges: first 60% training, next 20% calibration, final 20% test. Integer boundaries are `int(count * 0.6)` and `int(count * 0.8)`. Every attack capture goes entirely to test. At least one benign capture is required, and every resulting segment must contain at least 64 frames.

Window length is 64 frames and hop is 32. Windows stay within a segment; incomplete tails are omitted. A segment with `N` frames yields `(N - 64) // 32 + 1` windows. A positive window contains at least one attack-labeled frame. Overlapping windows and adjacent chronological splits remain statistically related; preventing overlap across boundaries does not create independent drives.

Car Hacking and ROAD get separate preparation outputs and model runs. Their vocabularies, scalers, and thresholds are not pooled.

## Prepared artifacts

Preparation requires a new or empty output directory and does not overwrite existing evidence.

| File | Contents |
| --- | --- |
| `<capture>.<split>.npy` | One-dimensional structured array for that capture segment |
| `vocabulary.npy` | Sorted unique CAN IDs from training frames only |
| `scaler.npz` | Twelve training feature means and population standard deviations |
| `metadata.json` | Dataset; window/hop; feature order; vocabulary size; split policy; segment provenance; manifest hash; timing audit |

Each frame stores `timestamp` (float64), `can_id` (uint32), `dlc` (uint8), `payload` (eight uint8 values), `label` (uint8), and `dt_bus`/`dt_id` (float32 seconds). Bus interarrival time uses the preceding frame; ID interarrival time uses the preceding occurrence of that ID. Histories reset per segment, using zero until a predecessor exists.

The complete continuous-feature order is:

```text
data0, data1, data2, data3, data4, data5, data6, data7,
dlc, can_id_code, log_dt_bus, log_dt_id
```

Known IDs receive codes `1..N`; unseen IDs receive `0`. Timing columns use `log1p` on seconds. Means and standard deviations use benign training frames, before variant-specific column selection. Standard deviations below `1e-8` become `1`; the loader applies `(value - mean) / std` without clipping. Categorical ID variants also receive unstandardized integer codes for embeddings.

Segment metadata records capture/family/role/split, filename, absolute source path, full-source SHA-256, frame count, and zero-based half-open source row bounds. The timing audit records first and last timestamp, largest and 99th-percentile bus gap, and labeled-frame count per segment.

The loader requires the current window/hop and feature order, a sorted valid vocabulary, finite scaler values with positive standard deviations, distinct segment files inside the dataset directory, expected frame dtype and row counts, and binary labels. It rejects attack-role training/calibration segments and attack-labeled frames in benign segments. The runner hashes prepared files into every run configuration so differing prepared artifacts cannot silently enter one repeated-seed summary.

## Preparation command

From the repository's CAN environment:

```powershell
.\.venv\Scripts\python.exe -m cavlab.can_experiment prepare --manifest examples/car_hacking_manifest.json --out data/processed/car_hacking-v2
```

Use a fresh output path when revising a manifest or conversion. The timing audit is a record to inspect, not automatic proof that data is free of recording artifacts or label leakage.
