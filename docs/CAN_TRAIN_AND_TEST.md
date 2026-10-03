# Cross-vehicle CAN evaluation: set_01

Captured and prepared on September 24, 2026. This is a recorded-CAN intrusion-detection benchmark, not a live vehicle test, a CARLA experiment, or vehicle-safety validation.

## Why this dataset

The prior GEM-CAN trace could not show whether the models detected brake or steering tampering without an overlapping DoS attack. This dataset offers a separate question that the current evidence does not answer: does a detector trained on one vehicle's benign CAN traffic remain useful on another vehicle?

The selected source split is `set_01`: its documented training vehicle is a 2011 Chevrolet Impala, and `test_02_unknown_vehicle_known_attack` is a 2016 Chevrolet Silverado. The provider's “known attack” name means those families occur somewhere in its training subset. This project uses only the attack-free Impala files for benign-only fitting, so the trained detectors do not see those attacks. The experiment is a zero-shot test on a second vehicle and four previously unseen attack families for these models; it is not learned-attack generalization. The dataset is released under CC BY 4.0. See the [dataset record](https://doi.org/10.11583/DTU.24805533), [dataset paper](https://doi.org/10.1016/j.cose.2024.103777), and [source repository](https://bitbucket.org/brooke-lampe/can-train-and-test).

## Scope and split

The importer selects ten files from source commit `2d293b6d0439c9a3d73c2e24b57943f9a6032162`:

- Two attack-free Impala training captures. Each is split chronologically into 60% fit, 20% calibration, and 20% normal holdout before windowing.
- Eight Silverado test captures: two each for DoS, force-neutral, RPM, and standstill. They remain test-only. Source labels are binary frame labels; a 64-frame window is positive if any frame in it is labeled `1`.

No attack labels or Silverado traffic contribute to model fitting, feature scaling, vocabulary construction, or threshold selection. The calibration threshold is set on Impala calibration windows at the existing 99th-percentile rule. Silverado normal-labeled context is reported as cross-vehicle test false positives, not used to adjust the threshold. This is a strict zero-shot vehicle-transfer test; it may expose a large benign distribution shift.

The prepared set has 60,342 training windows, 20,113 calibration windows, and 221,599 test windows at 64 frames per window and 32-frame hop. Its training-only CAN-ID vocabulary contains 51 IDs. Each Silverado capture has 98 unique IDs in its normal-labeled rows; pooled across the test files, those rows contain 107 unique IDs. All 51 Impala IDs appear, along with 56 additional Silverado IDs. The evaluation therefore includes substantial vehicle-specific ID shift.

## Import checks and timestamp treatment

The source CSVs use `timestamp,arbitration_id,data_field,attack`; there is no explicit DLC, so the importer derives it from the payload's hex length. Labels, CAN IDs, payload lengths, timestamp ranges, source sizes, and SHA-256 hashes are checked before preparation. The ten selected raw files total 371,398,789 bytes; exact byte counts and hashes are kept in the ignored local source manifest and prepared segment metadata.

The test captures contain 26 adjacent timestamp backsteps across 6,447,917 rows. The largest is 0.154972 ms. The manifest declares a 1 ms buffer. The importer stably emits rows in timestamp order and fails if a row is more than 1 ms behind the greatest timestamp already seen. Payloads and labels are unchanged. The test captures contain 6,927,437 normal-labeled frames and 164,167 attack-labeled frames. The observed backstep count and maximum lateness are saved per capture in prepared metadata. This is a documented timestamp-order correction; it is not evidence that the source's event-time clock is accurate to 1 ms.

Some nominally separate test files share long initial message sequences. In particular, the first 50,000 `(CAN ID, payload, label)` rows match between `rpm-4` and `standstill-4`, and 4,528 rows match between `rpm-3` and `standstill-3` when timestamps are ignored. These repeated prefixes mean that test windows are not all independent drive evidence. Results should include raw pooled counts, per-capture results, and a clear note about repeated context.

## Completed evaluation (September 25, 2026)

The fresh run completed all 15 model/seed fits and five summaries. Both the study child and frozen-source launcher exited with code 0. The copied source was verified unchanged at completion. The first attempt stopped during evaluation after six completed fits; it remains preserved separately and is not part of these results.

Each model used seeds 42, 43, and 44, 30 epochs, batch size 256, and learning rate 0.001. Each run fit on the same 60,342 benign Impala windows, froze its threshold at the 99th percentile of 20,113 benign Impala calibration windows, and then scored the 221,599 held-out windows. Those test windows contain 16,860 attack-positive windows and 204,739 negative windows. Windows are 64 frames long with 32-frame hops, so adjacent observations overlap by half.

Values below are mean ± sample standard deviation across the three seeds. Silverado negative-window FPR is computed only on normal-labeled windows inside its eight attack captures. Impala normal-holdout FPR is reported separately; it comes from the chronological tails of the same two source captures, not separate drives.

| Model | Silverado attack-window recall | Silverado attack-capture precision | Silverado negative-window FPR | Impala normal-holdout FPR | Calibration FPR | Forward median / p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dense | 17.78 ± 1.40% | 1.79 ± 0.11% | 88.93 ± 1.49% | 0.42 ± 0.03% | 1.00% | 1.009 ± 0.087 / 1.085 ± 0.095 |
| sequence | 50.89 ± 17.01% | 4.43 ± 1.41% | 99.87 ± 0.08% | 0.70 ± 0.08% | 1.00% | 2.287 ± 0.399 / 2.872 ± 0.659 |
| id | 100.00 ± 0.00% | 8.37 ± 0.00% | 100.00 ± 0.00% | 0.76 ± 0.02% | 1.00% | 2.544 ± 0.392 / 4.214 ± 1.463 |
| timing | 1.95 ± 0.74% | 3.22 ± 0.66% | 5.20 ± 1.08% | 0.73 ± 0.05% | 1.00% | 1.262 ± 0.002 / 1.397 ± 0.004 |
| combined | 100.00 ± 0.00% | 8.37 ± 0.00% | 100.00 ± 0.00% | 0.81 ± 0.02% | 1.00% | 2.206 ± 0.258 / 2.323 ± 0.236 |

### Attack-family recall

| Model | DoS | Force-neutral | RPM | Standstill |
| --- | ---: | ---: | ---: | ---: |
| dense | 12.18 ± 1.40% | 89.20 ± 0.98% | 90.57 ± 2.31% | 93.54 ± 1.32% |
| sequence | 47.19 ± 18.30% | 100.00 ± 0.00% | 100.00 ± 0.00% | 100.00 ± 0.00% |
| id | 100.00 ± 0.00% | 100.00 ± 0.00% | 100.00 ± 0.00% | 100.00 ± 0.00% |
| timing | 1.71 ± 0.72% | 3.98 ± 0.57% | 6.25 ± 2.00% | 4.99 ± 0.87% |
| combined | 100.00 ± 0.00% | 100.00 ± 0.00% | 100.00 ± 0.00% | 100.00 ± 0.00% |

Positive-window counts are imbalanced: 15,678 DoS, 176 force-neutral, 304 RPM, and 702 standstill windows. `Silverado attack-capture precision` above is computed over all windows in those attack captures, including the normal-labeled context, rather than only the positive windows.

There is no useful detector tradeoff in this test. The ID-only and combined models catch every attack-positive window but also flag every negative window in each of the eight Silverado files. The sequence model has near-100% Silverado negative-window FPR. Timing has the lowest target-vehicle FPR (5.20%) but catches only 1.95% of attack-positive windows. Dense has higher recall on three families but flags 88.93% of Silverado negative windows. The contrast with below-1% Impala holdout FPR is consistent with strong vehicle/domain shift, not a dependable cross-vehicle detector.

The generated [summary](../runs/reports/can-train-test-set01-cross-vehicle-v1-retry-20260924/summary.md), [machine-readable metrics](../runs/reports/can-train-test-set01-cross-vehicle-v1-retry-20260924/summary.json), and [per-capture report](../runs/reports/can-train-test-set01-cross-vehicle-v1-retry-20260924/capture_metrics.csv) are local ignored artifacts. The capture CSV has all 150 capture/seed rows, raw confusion counts, and rates. Across individual Silverado captures, ID and combined each have 100% negative-window FPR; timing's capture-level mean FPR is about 4.7–5.4%, while attack-window recall ranges from about 0.5% to 12.8%. Dense DoS recall is only about 10–12%, despite stronger recall on the other families.

The report also compares two simple rules. `unseen_id_any` has 100% Silverado attack recall and 100% Silverado negative-window FPR, with 0% FPR on the Impala holdout. A bus-rate rule calibrated at 1,741.63 CAN frames/s has 100% Silverado attack recall and 100% Silverado negative-window FPR, with 1.28% Impala holdout FPR. Neither is useful as a detector here; the ID rule is a direct demonstration that vehicle-specific IDs alone generate alerts on benign target traffic.

The episode measure differs from window recall: 33 attack episodes were grouped using a 1-second gap, and a hit requires a flagged window to contain an injected frame. Dense, sequence, ID, and combined recorded 33/33 episode hits per seed; timing recorded 10–12/33. On the two Impala normal-holdout tails, false-alert episode rates were:

| Model | False-alert episodes/hour (mean ± sample SD) |
| --- | ---: |
| dense | 580 ± 40 |
| sequence | 936 ± 98 |
| id | 1,124 ± 106 |
| timing | 941 ± 103 |
| combined | 803 ± 59 |

This rate is normalized from only 0.124 hours (about 7.4 minutes) of held-out Impala exposure, so it is highly uncertain and must not be treated as an operational rate. Episode hits do not mean most attack windows were flagged.

Latency is a batch-one `model.score` forward pass with inputs already on the selected device: 10 warm-ups and 100 measured repetitions. It excludes CAN parsing, window construction, host-to-device transfer, and alert handling. These numbers are model-scoring measurements, not end-to-end detection latency.

## Clean Silverado follow-up (September 25, 2026)

The DTU source also provides set_03/train_01/attack-free-3.csv and attack-free-4.csv, which its repository maps to the 2016 Chevrolet Silverado. I added these as test-only benign captures for the already-trained set_01 Impala models. The two source files contain 1,711,471 and 1,295,306 attack-free frames, each with 98 unique IDs; together they span about 19.5 minutes and yield 93,959 test windows. Their SHA-256 hashes and pinned source commit are recorded in the ignored local manifest and evaluation report.

No model was retrained and no threshold was adjusted. The evaluation data was prepared with the same two Impala training files and the original eight Silverado attack captures. The original ten prepared segments were byte-identical to the completed baseline; vocabulary and scaler arrays were identical. Before each model/seed score, the script recomputed benign Impala calibration scores and reproduced every saved calibration array and frozen threshold.

Window false-positive rate (mean ± sample SD over seeds 42, 43, and 44) was:

| Model | Clean Silverado window FPR | Merged false-alert episodes/hour |
| --- | ---: | ---: |
| dense | 90.06 ± 1.38% | 19,668 ± 2,125 |
| sequence | 99.92 ± 0.07% | 224 ± 197 |
| id | 100.00 ± 0.00% | 6.2 ± 0.0 |
| timing | 4.86 ± 1.01% | 5,201 ± 413 |
| combined | 100.00 ± 0.00% | 6.2 ± 0.0 |

The lower timing-model FPR comes with the earlier result that it detected only 1.95% of Silverado attack windows. The high false-positive rates on clean captures are similar to those on negative windows inside Silverado attack files, so the earlier problem was not limited to attack-capture context. The very low episode count for ID and combined is misleading by itself: both flag every window, causing one nearly continuous alarm interval per capture. Episode counts merge overlapping 64-frame windows and should be read alongside window FPR.

These are two additional source files from the same vehicle, not verified separate trips or collection dates; source metadata does not establish session independence. The exposure is about 19.5 minutes, so neither FPR nor episodes/hour is an operational estimate. This remains offline recorded-CAN evaluation, with no CARLA, live-bus, collision, or vehicle-safety validation. The local [summary](../runs/reports/can-train-test-set01-silverado-clean-v1/summary.md), [per-capture metrics](../runs/reports/can-train-test-set01-silverado-clean-v1/capture_metrics.csv), and [machine-readable report](../runs/reports/can-train-test-set01-silverado-clean-v1/summary.json) retain the results and hashes.

Reproduction command from the repository root:

    .\.venv-road-gpu\Scripts\python.exe -m scripts.analyze_can_train_test_set01_silverado_benign --study runs\can\can-train-test-set01-cross-vehicle-v1-retry-20260924\results --baseline-data data\processed\can-train-test-set01-cross-vehicle-v1 --evaluation-data data\processed\can-train-test-set01-silverado-clean-v1 --out runs\reports\can-train-test-set01-silverado-clean-v1

## Frozen-model evaluation on Forester and Traverse captures (September 25, 2026)

I extended the same Impala-trained models to the other two vehicle mappings in the dataset: the 2017 Subaru Forester and 2011 Chevrolet Traverse. Vehicle mappings and source labels are described in the [pinned source README](https://bitbucket.org/brooke-lampe/can-train-and-test/raw/2d293b6d0439c9a3d73c2e24b57943f9a6032162/README.md) and the [DTU dataset record](https://data.dtu.dk/articles/dataset/can-train-and-test/24805533). The source labels these files as `test_02_unknown_vehicle_known_attack`; however, the models in this project were trained only on benign Impala traffic, so none of the target attack frames were used in fitting.

This test used the same 15 saved model/seed runs (five variants × seeds 42, 43, and 44), each trained on 60,342 benign Impala windows and calibrated on 20,113 benign Impala windows with the saved 99th-percentile threshold. No model was retrained and no threshold was adjusted. Before scoring, the original 14 prepared baseline segments matched byte-for-byte, and the ID vocabulary and scaler matched the completed study. Recomputed Impala calibration score arrays matched the saved arrays within tolerance, and all frozen thresholds were reproduced.

The test scored 30 target captures and 892,866 Forester/Traverse windows per model/seed. Forester has 2 attack-free captures (39,258 windows) plus 12 attack captures (263,901 windows, 5,161 positive windows). Traverse has 2 attack-free captures (45,725 windows) plus 14 attack captures (543,982 windows, 27,560 positive windows). Clean FPR below uses only attack-free captures; attack-file negative FPR uses normal-labeled windows inside attack captures. Values are mean ± sample SD across the three seeds.

| Model | Target vehicle | Clean FPR | Attack-file negative FPR | Attack recall | Attack precision |
| --- | --- | ---: | ---: | ---: | ---: |
| dense | 2017 Subaru Forester | 99.85 ± 0.06% | 99.89 ± 0.03% | 99.90 ± 0.05% | 1.96 ± 0.00% |
| dense | 2011 Chevrolet Traverse | 36.49 ± 1.97% | 34.45 ± 1.87% | 42.60 ± 1.83% | 6.19 ± 0.07% |
| sequence | 2017 Subaru Forester | 99.31 ± 0.50% | 99.52 ± 0.36% | 99.43 ± 0.43% | 1.95 ± 0.00% |
| sequence | 2011 Chevrolet Traverse | 96.80 ± 0.63% | 96.20 ± 0.65% | 96.34 ± 0.63% | 5.07 ± 0.00% |
| id | 2017 Subaru Forester | 100.00 ± 0.00% | 100.00 ± 0.00% | 100.00 ± 0.00% | 1.96 ± 0.00% |
| id | 2011 Chevrolet Traverse | 100.00 ± 0.00% | 100.00 ± 0.00% | 100.00 ± 0.00% | 5.07 ± 0.00% |
| timing | 2017 Subaru Forester | 1.81 ± 1.22% | 2.14 ± 1.58% | 21.33 ± 1.48% | 26.24 ± 23.40% |
| timing | 2011 Chevrolet Traverse | 2.33 ± 0.55% | 2.26 ± 0.56% | 15.13 ± 0.56% | 26.90 ± 4.72% |
| combined | 2017 Subaru Forester | 100.00 ± 0.00% | 100.00 ± 0.00% | 100.00 ± 0.00% | 1.96 ± 0.00% |
| combined | 2011 Chevrolet Traverse | 73.76 ± 19.25% | 76.35 ± 17.67% | 80.10 ± 14.11% | 5.34 ± 0.26% |

The timing variant had the lowest false-positive rates on both target vehicles, but detected only 21.33% of Forester and 15.13% of Traverse attack windows. Dense was less likely to flag benign Traverse windows but recalled only 42.60% of attacks; on Forester it flagged almost every window. Sequence, ID-only, and combined variants had very high false-positive rates, even where recall was near 100%. No model offers a useful zero-shot operating point across these two vehicles. Family counts are highly imbalanced; the [full report](../runs/reports/can-train-test-set01-forester-traverse-v1/summary.md) contains per-family recall/FPR, per-capture confusion counts, overall precision/recall/FPR, per-seed variation, and hashes.

### Timestamp handling and limits

The added captures were audited for timestamp backsteps. `set_04_interval-1.csv` contained 3,424 adjacent backsteps and a maximum lateness of 5.339146 ms. The additional 32 target and Silverado-clean files were prepared using a stable 6 ms bounded reorder, which covers the largest observed lateness; the original 10 set_01 fit/calibration/test files retain their 1 ms setting. This ordering choice affects timing features and must stay attached to these results. It does not demonstrate 6 ms clock accuracy.

The source provides two attack-free files per target, but does not establish independent trips or collection dates. Repeated seeds reuse these same files, and half-overlapping 64-frame windows are not independent observations. The evaluation uses recorded CAN labels; it is not live-bus monitoring, CARLA integration, physical-collision testing, vehicle-safety validation, or evidence of fleet-wide generalization. The result is best read as evidence of strong vehicle/domain shift under a frozen Impala calibration.

The local [multi-vehicle summary](../runs/reports/can-train-test-set01-forester-traverse-v1/summary.md), [per-capture metrics](../runs/reports/can-train-test-set01-forester-traverse-v1/capture_metrics.csv), [per-vehicle metrics](../runs/reports/can-train-test-set01-forester-traverse-v1/vehicle_metrics.csv), [per-family metrics](../runs/reports/can-train-test-set01-forester-traverse-v1/family_metrics.csv), and [machine-readable evidence](../runs/reports/can-train-test-set01-forester-traverse-v1/summary.json) are local ignored artifacts. The manifest is [examples/can_train_test_set01_multi_vehicle_manifest.json](../examples/can_train_test_set01_multi_vehicle_manifest.json).

Rebuild into new empty output directories. The optional downloader fetches selected files from the pinned public source revision and verifies their SHA-256 before preparation:

```powershell
.\.venv-road-gpu\Scripts\python.exe -m scripts.prepare_can_train_test_set01_multi_vehicle --manifest examples\can_train_test_set01_multi_vehicle_manifest.json --out data\processed\can-train-test-set01-multi-vehicle-rebuild-v1 --download-missing
.\.venv-road-gpu\Scripts\python.exe -m scripts.analyze_can_train_test_set01_forester_traverse --study runs\can\can-train-test-set01-cross-vehicle-v1-retry-20260924\results --baseline-data data\processed\can-train-test-set01-cross-vehicle-v1 --evaluation-data data\processed\can-train-test-set01-multi-vehicle-rebuild-v1 --out runs\reports\can-train-test-set01-forester-traverse-rebuild-v1
```

This completes the remaining reciprocal unknown-vehicle pairings in this dataset. Any model or threshold changes informed by these results need a separate untouched capture/session for the next evaluation.

### Reproduction and limits

The run used a new output directory so the interrupted attempt was retained:

```powershell
.\.venv-road-gpu\Scripts\python.exe scripts\run_frozen_can_study.py `
  --data data\processed\can-train-test-set01-cross-vehicle-v1 `
  --out runs\can\can-train-test-set01-cross-vehicle-v1-retry-20260924 `
  --variants dense sequence id timing combined `
  --seeds 42 43 44 --epochs 30 --batch-size 256 `
  --learning-rate 0.001 --device cuda --threads 2 --run
```

The verified report was generated with:

```powershell
.\.venv-road-gpu\Scripts\python.exe -m scripts.summarize_can_train_and_test_set01 `
  --study runs\can\can-train-test-set01-cross-vehicle-v1-retry-20260924\results `
  --data data\processed\can-train-test-set01-cross-vehicle-v1 `
  --out runs\reports\can-train-test-set01-cross-vehicle-v1-retry-20260924
```

Detailed artifacts remain local under `runs/can/can-train-test-set01-cross-vehicle-v1-retry-20260924/` and the generated report under `runs/reports/can-train-test-set01-cross-vehicle-v1-retry-20260924/`; model weights and raw captures are not committed. Seeds share identical captures and splits, so their variation is initialization sensitivity, not independent drive evidence. The normal-labeled Silverado windows are context within attack recordings, not an independent benign Silverado recording. Some captures share long prefixes, including 50,000 matching `(CAN ID, payload, label)` rows in `rpm-4`/`standstill-4` when timestamps are ignored.

The project applies a stable 1 ms bounded timestamp reorder; the set_01 test data had 26 adjacent backsteps across 6,447,917 rows, with a largest backstep of 0.154972 ms. This is a declared preprocessing step, not proof that the source clock is accurate to 1 ms. The dataset labels injected CAN frames; it contains no linked CARLA trajectory, collision outcome, or live vehicle response. This is one Impala-to-Silverado dataset comparison, not fleet-wide generalization, vehicle-safety validation, or CARLA validation.

## Local evidence

- Prepared dataset: `data/processed/can-train-test-set01-cross-vehicle-v1/` (ignored by Git).
- Raw files and pinned hashes: `data/raw/can_train_test_set01/` (ignored by Git).
- Manifest generator and fixed file checks: `scripts/prepare_can_train_and_test_set01.py`.
- Rebuild command from the repository root: `.\.venv\Scripts\python.exe -m scripts.prepare_can_train_and_test_set01`.
- Generated split manifest: `examples/can_train_test_set01_manifest.json`.
- Completed retry launcher and source verification: `runs/can/can-train-test-set01-cross-vehicle-v1-retry-20260924/launcher.json` and `source_manifest.json`.
- First interrupted attempt, retained but excluded from results: `runs/can/can-train-test-set01-cross-vehicle-v1-20260924/`.
