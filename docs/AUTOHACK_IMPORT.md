# AutoHack C-CAN import

This preparation creates inputs for the existing binary CAN detector. It does not train models or validate vehicle safety.

## Source and provenance

The source is the AutoHack dataset, released under CC BY 4.0 and described on the [official dataset page](https://mose.kookmin.ac.kr/mose/AutoHackDataset.do) and [Zenodo record](https://zenodo.org/records/20321379). The locally used archive is `data/raw/autohack/Autohack2025_Dataset.zip` (309,108,946 bytes; MD5 `78193f5f4927d7799952d35044657dc2`; SHA-256 `7b6112b98f775e2b66ca3aea229754ab1eb30b11020343a674f4c5723d570a51`). The archive's embedded README carries a different DOI badge (`10.5281/zenodo.19661007`); this discrepancy is retained in the source artifact and should be reconciled with the dataset authors before publication.

The import validates total and per-interface row counts, C-CAN class counts, timestamps, CAN IDs, DLC/payload lengths, and the archive hashes before model preparation. The combined CSV stores a label beside each frame, so conversion does not join separate data and label files.

## Conversion and split policy

The project monitor has no bus field and CAN IDs overlap across AutoHack interfaces, so this first evaluation uses C-CAN only. `Arbitration_ID` is parsed as a hexadecimal source token and converted to an integer ID. The AutoHack paper describes its model feature as a decimal-format CAN ID ([Table 7](https://www.usenix.org/system/files/vehiclesec26-song.pdf)), which is consistent with that conversion. The raw dataset page's numeric example and the paper do not explicitly define the radix of digit-only source tokens, however. The original token is preserved in the test sidecar, and this remaining assumption must stay visible in claims that depend on CAN-ID numeric semantics.

The official train session is kept in source order and divided at 80% of its C-CAN rows. Both portions retain the original frame sequence and labels. The loader excludes every 64-frame fit/calibration window containing an attack frame, and the scaler and ID vocabulary use only Normal-labeled frames in the fit portion. Timing history resets after positive frames in these mixed train/calibration captures, so attack timing does not carry into later clean windows. No windows cross the fit/calibration boundary. Attack rows stay in the raw prepared arrays for provenance, but never enter fitting or threshold calibration windows.

The official test session remains in original C-CAN order with every row retained. `Normal` maps to benign and each attack label maps to attack for binary window scoring. Windows are 64 frames with a 32-frame hop; a test window is positive if any constituent frame is an attack. Original test labels, payloads, IDs, timestamps, and source-row positions are preserved in `autohack_test_frame_labels.csv.gz`. The core experiment report groups attacks in aggregate; the separate AutoHack family report uses this sidecar to measure window recall by attack type. It also has no separate benign-only test capture; its negative-window false-positive rate is measured inside the official mixed test session.

AutoHack is from one vehicle. This split supports an independent-session evaluation, not cross-vehicle generalization. Attack rows are a small portion of the source, so accuracy alone is not an adequate summary.

## Reproduce the preparation

Run from the repository root with a fresh output path:

```powershell
.\.venv\Scripts\python.exe -m scripts.prepare_autohack_dataset
```

The script writes three converted CSVs, a row-aligned test label sidecar, and a source manifest under `data/raw/autohack/converted-c-can-window-mask-v1/`, then writes the prepared data and import report under `data/processed/autohack-c-can-window-mask-v1/`. It refuses to overwrite either directory. A successful run validates the produced train/calibration/test loaders and window labels but starts no training run.

The full five-variant, three-seed comparison uses the fixed final epoch and freezes each seed's threshold from benign calibration windows before evaluating the official test session:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_can_study --data data/processed/autohack-c-can-window-mask-v1 --out runs/can/autohack-c-can-window-mask-v1-study --device cuda --threads 2 --run
```

After a study completes, validate score/label alignment and summarize the binary alert model by attack family:

```powershell
.\.venv\Scripts\python.exe -m scripts.summarize_autohack_families --study runs/can/autohack-c-can-window-mask-v1-study
```

For exploratory diagnosis, compare the saved models with an unseen-ID rule and a high bus-rate rule. The rate cutoff is frozen from clean calibration windows. This report evaluates the already-used test session and is not independent validation:

```powershell
.\.venv\Scripts\python.exe -m scripts.analyze_autohack_baselines --study runs/can/autohack-c-can-window-mask-v1-study
```

The sparse-event pooling analysis reuses saved `id` and `combined` checkpoints. It compares mean, top-four-mean, and maximum per-frame scoring, setting each threshold from clean calibration windows:

```powershell
.\.venv\Scripts\python.exe -m scripts.analyze_autohack_sparse_pooling --study runs/can/autohack-c-can-window-mask-v1-study
```

Both reports are exploratory because they use the official test session that has already informed model development. Preserve a new independent test session for future validation.

The family report counts windows that overlap at least one frame of each attack family; windows overlapping multiple families contribute to each applicable family recall. It also verifies the frozen calibration threshold, predictions, source row alignment, and test class counts. The negative-window false-positive rate comes from normal-labeled windows inside the mixed official test session; AutoHack does not provide a separate normal-only C-CAN test capture in this import. These results are an offline, single-vehicle dataset benchmark, not a live IDS or vehicle-safety evaluation.
