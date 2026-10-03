# ROAD dataset preparation

This record describes how I prepare ROAD as a separate evaluation dataset for the offline CAN anomaly-detection study. ROAD is not mixed with Car Hacking data, and its thresholds, vocabulary, scaler, and fits are kept separate.

## Source and local handling

The data comes from the [ROAD paper](https://doi.org/10.1371/journal.pone.0296879) and its [Zenodo archive](https://zenodo.org/records/10462796). The local archive is checked against MD5 `cab184cfc2fe12c0834bc46188c0f330` and SHA-256 `0e4fe6ed7f99b5cdabf6b772c91a2025c614a071ba8579c532904d0ef7aea5f6` before extraction. The preparation script extracts the raw candump logs, capture metadata, and dataset documentation only; derived signal tables and archive packaging files are excluded. Raw files remain under ignored `data/raw/` paths.

The archive contains 12 ambient captures and 33 attack captures. The manifest uses 12 benign ambient captures and 29 injection captures with frame-level injection metadata. Four accelerator captures are recorded in the manifest as excluded state-level scenarios: their descriptions report vehicle behavior after injection, but they provide no injection interval, CAN ID, or payload mask for labeling individual CAN frames. They are not relabeled as frame-level attacks.

## Injection labels

ROAD stores injection intervals as elapsed seconds from the start of each capture, while candump timestamps use a large capture-specific clock origin. The reader subtracts the first timestamp when `interval_timebase` is `capture_elapsed`. Each positive frame must satisfy both conditions:

1. Its elapsed timestamp falls inside the inclusive injection interval.
2. Its CAN ID and each fixed payload byte match the metadata pattern. `XXX` in the metadata means any ID; `XX` in a payload position means a wildcard byte.

This rule excludes normal context frames that happen to occur during an injection interval. The metadata rule yields nonzero matching frames for all 29 selected attack captures. In the `correlated_signal_attack_3` pair, the original has 1,265 matching rows and its masquerade counterpart has 1,263; the two extra original rows are exactly at the interval endpoints. I preserve the inclusive metadata rule and report this pair-specific difference rather than silently changing the endpoints.

Preparation produced 41 whole-capture segments: 7 train, 2 calibration, and 32 test (3 benign ambient plus 29 attack captures). It retained 27,415,983 frames in total, of which 62,513 are injection-pattern matches. The 106-ID vocabulary is fitted from training captures only. Attack-pattern frame counts were:

| Attack family | Matching frames |
| --- | ---: |
| Correlated signal | 10,978 |
| Fuzzing | 1,055 |
| Maximum engine coolant temperature | 86 |
| Maximum speedometer | 23,378 |
| Reverse light off | 10,952 |
| Reverse light on | 16,064 |
| **Total** | **62,513** |

At a 64-frame window and 32-frame hop, preparation yields 357,329 training windows, 62,387 calibration windows, and 436,971 test windows. The test set has 47,537 positive windows. Its 334,938 `normal`-family negative windows come from the three held-out benign captures; attack-capture context contributes additional negative-labeled windows and remains a separately described population.

The four excluded accelerator logs may support a separate behavior-level study after a documented annotation protocol is established. They do not provide supervised injection-frame labels for the current pipeline.

## Capture-level split

Ambient captures are assigned as whole files before windowing. The split is defined in `examples/road_manifest.json`:

| Split | Captures | Approximate benign duration |
| --- | --- | ---: |
| Train | Seven dynamometer captures: basic long, extended long/short, winter, all-bits exercise, idle/radio/infotainment, and reverse | 86.69 min |
| Calibration | Basic-short and radio/infotainment dynamometer captures | 13.92 min |
| Test | Both on-road captures and the dynamometer benign-anomaly capture | 78.18 min |

The held-out ambient test set therefore includes on-road conditions and a capture with benign events such as door/seatbelt activity. One road capture is much longer than the others, so results should include each benign capture's false-alert rate and a capture-macro summary in addition to pooled counts.

All ROAD data is from one vehicle. These are disjoint capture files, not independently verified vehicles, drivers, or collection sessions. The ROAD ambient captures contain benign traffic only, so they measure false alerts and benign-condition behavior; attack recall comes from the separate, metadata-labeled attack captures.

## Reporting rules and limitations

The existing evaluator's overall test FPR includes all negative-labeled test windows, including context windows in attack captures. For benign operating-condition results, report the `normal` family, which contains only held-out ambient captures, and show per-capture results. Keep the all-test-population FPR as a separate metric so the denominator is explicit. A capture with an attack can contain both positive and negative windows; a negative context window is not another benign drive.

Frame-level detection and vehicle consequences are separate outcomes. A positive CAN window says the recorded injection pattern was present; it does not establish that the detector prevented the described physical effect. Any later accelerator scenario study needs a separately reviewed behavior timeline and outcome label, with timing linked to the injection and detector alert. The four accelerator captures cannot be treated as per-frame positives because their injection details are absent.

ROAD is a dataset replication, not transfer validation. A single vehicle cannot establish cross-vehicle generalization. Its multiple attack captures do not replace long benign exposure, independent vehicle data, fault/overload measurements, or an operational hazard analysis. If ROAD test results guide changes to model, features, thresholds, or preprocessing, reserve a new untouched holdout before making final performance claims.

## Reproduction

From PowerShell in the repository:

```powershell
.\.venv\Scripts\python.exe scripts\prepare_road_dataset.py
.\.venv\Scripts\python.exe -m cavlab.can_experiment prepare --manifest examples\road_manifest.json --out data\processed\road-capture-v1
```

The first command verifies the archive checksums and regenerates the manifest. The second writes the separate prepared dataset. Use a fresh output directory for any revised manifest or label rule.

The formal model comparison uses the same five configurations, three seeds, 30 epochs, batch size 256, and learning rate 0.001 as the Car Hacking comparison. I use the separate CUDA-enabled PyTorch 2.14 environment on the local GTX 1660 Ti; the existing CPU environment remains available for reproducing the prior runs.

```powershell
.\.venv-road-gpu\Scripts\python.exe scripts\run_frozen_can_study.py --data data\processed\road-capture-v1 --out runs\can\road-comparison-20260923 --variants dense sequence id timing combined --seeds 42 43 44 --epochs 30 --batch-size 256 --learning-rate 0.001 --device cuda --threads 2 --run
.\.venv-road-gpu\Scripts\python.exe scripts\summarize_road_captures.py --study runs\can\road-comparison-20260923\results --data data\processed\road-capture-v1 --out runs\reports\road-capture-comparison-20260923
```

A one-epoch CUDA sequence pilot completed in about 3.5 minutes including evaluation. The pilot is a runtime check only and is excluded from model-performance summaries. The five-variant, three-seed comparison completed on September 23, 2026, with child exit code 0 and verified, unchanged source snapshots. The [ROAD case studies](ROAD_CASE_STUDIES.md) explain representative saved outcomes and limits; the detailed capture-level report remains under the local `runs/reports/road-capture-comparison-20260924-verified/` directory.


## Timing interpretation update (2026-09-29)

The [timing diagnosis](ROAD_TIMING_DIAGNOSIS.md) records source obfuscation and timestamp limitations omitted from the initial timing implementation. Treat the first per-ID timing result as a failed fixed operating point with a documented source-semantics confound. Historical prepared arrays and study reports remain preserved. The [v2 plan](ROAD_TIMING_V2_PLAN.md) specifies the correction and comparison.


## Timing source-semantics follow-up

A fixed v2 analysis compared the original timing rule with ROAD filler ID 0xFFF excluded, and repeated that source-aware condition using exact integer microsecond ticks parsed from the raw decimal timestamps. The change removes the specific filler-ID eligibility confound but does not make per-ID timing effective on this split: attack-window recall is 0.324% at 0.646% pooled clean test FPR, with 17 of 29 annotated events hit. Exact timestamp arithmetic made no difference to the 32 test-capture classification counts.

The paper reports timestamp accuracy of 100 microseconds. Exact parsing avoids float-subtraction artifacts but cannot recover physical precision. This remains an offline sensitivity analysis on previously inspected ROAD recordings from one vehicle. See the [v2 results and limitations](ROAD_TIMING_V2_RESULTS.md); do not use it as cross-vehicle, CARLA, live-monitor, or safety validation.
