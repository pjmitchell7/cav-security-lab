# GEM-CAN import and evaluation plan

This is a second, separately prepared CAN dataset for the offline detector study. Models are trained and calibrated only on the normal capture, then evaluated on a chronological normal holdout and the separate mixed attack trace. The work is a dataset replication on another vehicle platform; it is not zero-shot transfer, live-bus testing, or vehicle-safety validation.

## Source and local handling

The source is the [current GEM-CAN v3 Zenodo record](https://zenodo.org/records/19161139), paired with its [Data in Brief article](https://doi.org/10.1016/j.dib.2026.112805). The archive used locally is `data/raw/gem_can/GEM_CAN_Dataset_R2.zip` (2,438,377 bytes; MD5 `03f7a86ed05da9ab282f2886bf9b3ca3`; SHA-256 `4cf59d12bd12986473f66e8942cf977872ca8a7b80ab4c25c99a368707334c3a`). The current standalone metadata is `data/raw/gem_can/GEM_CAN_metadata_v3.json` (MD5 `68aa81594b2a5efdd02206394f72708b`; SHA-256 `2a3de66ffb82a68a2c22584c3262fd101b7acfa9944f5e53ea388fed71a49fb7`). The v3 ZIP has the same MD5 as the earlier v2 archive; v3 adds separately updated README and metadata files. Raw downloads and prepared arrays are ignored by Git. The Zenodo page identifies the record as open, but no license value was visible when the archive was captured; confirm reuse terms before redistribution.

The archive contains a 100,000-frame normal GEM e6 capture, a 43,444-frame mixed attack capture, and their raw PCAN exports. The raw normal JSON has a `Time Offset (ms)` field; the attack TRC header says `Time Offset [ms]`. Every normal CSV row was matched to its raw JSON record and every attack CSV row to its raw TRC record before preparation. Both CSV time columns are converted from milliseconds to seconds by dividing by 1,000. This follows the raw capture headers even though the article and README describe CSV timestamps as seconds. It also lets the documented DoS window map to 5.666–21.782 seconds.

The raw attack CSV contains 79 adjacent timestamp reversals, with a maximum backward step of 0.814 ms. The importer orders frames stably by timestamp and original CSV row before feature extraction. The sidecar retains each frame's original source row, so the correction can be audited and labels remain aligned. The timing-aware model must be interpreted with this preprocessing choice visible.

## Label and metadata audit

The archive's mixed attack capture contains 41,080 DoS frames, 663 brake-tampering frames, 662 steering-tampering frames, and 1,039 normal frames. The published article and v3 README report 1,038 normal frames and 43,443 total rows, one fewer than the local archive's 43,444 rows. The importer preserves the archive's rows and records its counts. Every positive row was checked against the family-specific CAN ID and exact payload documented by the source. The source's 100 ms label buffer is not applied a second time.

The older metadata embedded inside the ZIP says brake and steering injection intervals are 11,100 ms (11.1 s). The current v3 standalone metadata, raw TRC, and the 2026 article support an approximately 11 ms cycle (about 90 Hz); the source trace's repeated tampering messages are spaced about 11 ms apart. The attack-rate discrepancy is resolved in favor of v3, but the older embedded metadata remains part of the archive and should be disclosed when reproducing the source.

The article describes the normal capture as 15 minutes, but the matched raw timestamps span 368.23 seconds (about 6.14 minutes). This shorter benign exposure limits the false-alert estimate. The published article describes a stationary vehicle during attack injection. The attack labels indicate attack messages in the trace; they do not encode a successful mitigation or prove that the IDS prevented a physical effect. The dataset represents one GEM e6 vehicle, one normal recording, and one mixed attack recording.

## Fixed split and model protocol

The importer assigns the normal capture chronologically to 60% fit, 20% calibration, and 20% normal holdout before creating 64-frame windows with a 32-frame hop. The separate attack trace is test-only. Vocabulary and scaling are learned from fit frames only. The decision threshold is the 99th percentile, using the project's `higher` quantile rule on benign calibration scores, and is frozen before test scoring. The full five-variant comparison uses seeds 42, 43, and 44, 30 epochs, batch size 256, and learning rate 0.001. No checkpoint or threshold is selected from test labels.

The five configurations are `dense`, `sequence`, `id`, `timing`, and `combined`. The ID variant is the current AutoHack baseline candidate, but the GEM study refits it on GEM normal traffic. Results therefore compare the pipeline across datasets and do not show that a model trained on one vehicle transfers to another.

Report three negative populations separately:

1. **Calibration FPR:** benign windows used to set the threshold. This is a calibration operating point, not a held-out false-alarm estimate.
2. **Normal-capture holdout FPR:** the final chronological 20% of the single normal recording. This is disjoint in time from fit/calibration, but it is not a separate drive or vehicle.
3. **Attack-trace normal-window FPR:** normal-labeled windows within the mixed attack capture. This small population is reported separately from attack recall.

Report recall by DoS, brake tampering, and steering tampering from the preserved frame-label sidecar. A 64-frame window is positive for a family when it contains one or more frames from that family. Overlapping windows are correlated; the number of frames, positive windows, and missed windows should accompany percentages. Include between-seed variation and model-forward latency scope. Do not call forward-pass latency end-to-end detector latency.

## Reproduce

The raw archive and v3 metadata are local and ignored by Git. From PowerShell at the repository root, audit the archive and prepare a new processed directory:

```powershell
.\.venv\Scripts\python.exe -m scripts.prepare_gem_can_dataset
```

The importer verifies the archived source files against their raw PCAN counterparts and writes canonical CSVs under `data/raw/gem_can/converted-v3/`. Prepared arrays and a sorted-frame label sidecar go under `data/processed/gem-can-v3/`. It refuses to overwrite either output directory.

Run the fixed five-variant, three-seed comparison into a fresh path:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_can_study --data data/processed/gem-can-v3 --out runs/can/gem-can-v3-comparison-YYYYMMDD --variants dense sequence id timing combined --seeds 42 43 44 --epochs 30 --batch-size 256 --learning-rate 0.001 --device auto --threads 2 --run
```

After completion, verify saved scores, frozen thresholds, and frame/family alignment:

```powershell
.\.venv\Scripts\python.exe -m scripts.summarize_gem_can_families --study runs/can/gem-can-v3-comparison-YYYYMMDD
```

The analysis reads saved artifacts only; it does not train models or retune thresholds. Keep the processed arrays, model artifacts, logs, and source archive out of Git.

## Limits

- This is an offline binary anomaly-detection benchmark over one vehicle and two captures. It is not CAN hardware or CARLA validation.
- The normal-only holdout reuses one normal recording. The mixed attack trace contains few negative windows and is DoS-heavy, so pooled precision depends on this dataset's attack prevalence.
- The 64-frame window and 32-frame hop make neighboring decisions correlated.
- Exact payload matching in the source labels and ID-based novelty can make attacks easier to detect than unseen operational attacks. Include simple ID-novelty and high-rate rules as diagnostic baselines.
- An alarm does not establish that a vehicle response was blocked or a collision avoided. The dataset's reported actuator response and bus-load observations are source claims, not outcomes of this project's monitor.
