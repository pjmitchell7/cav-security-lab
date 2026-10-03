# Saved-score family and unfamiliar-ID audit

**Status:** completed 2026-09-29. This is a post-hoc diagnostic of the completed three-vehicle leave-one-vehicle-out (LOSO) study. It does not train or change models, thresholds, or source study artifacts.

## Why this check came next

The prior threshold-only analysis showed that setting a cutoff from one benign capture could lower false positives on a second capture, while sharply lowering attack-window recall. That did not establish whether every attack family was poorly ranked. This audit asks two narrower questions using the already saved scores: whether particular attack families score above a separate benign capture, and whether scores vary with the fraction of CAN IDs missing from the source vehicle's learned vocabulary.

## Method and integrity checks

The audit read all three completed LOSO folds and all 45 model/seed score files (five variants, three seeds, three held-out vehicles). It checked each score file against the verified LOSO report's SHA-256 inventory and reconstructed expected target test-window rows from the prepared CAN frames. Capture, family, binary label, and window start/end fields had to align exactly before metrics were calculated. It also rechecked the source benign-only cutoff and saved binary flags.

For each held-out vehicle, variant, seed, and reciprocal clean-capture direction, it compared:

- The original source-vehicle benign q99 cutoff.
- A q99 cutoff recalculated from the entire first target benign capture, evaluated on the other full benign capture and the target attack captures.

Neither attack labels nor the clean evaluation capture determined either threshold. Ranking metrics compare one attack family at a time with normal windows from the reciprocal target clean capture. The pooled family-vs-clean AP uses all attack-positive windows against that same clean capture. AP depends on this constructed class mix and is not deployment precision. Attack-context FPR, measured among negative windows inside attack captures, remains separate.

For OOV, each window's value is the fraction of its 64 frames whose CAN IDs are absent from that held-out fold's source-training vocabulary. The bins describe association only. A window is attack-positive if any frame in it is labeled attack. Windows are 64 frames with a 32-frame hop, so adjacent windows overlap and are correlated. Reciprocal directions reuse the same files and do not represent independent drives.

## Main result at the target-benign q99 cutoff

Each cell below averages three seeds and two reciprocal directions for one variant. FPR is measured on the second benign capture; recall is measured on labeled attack windows. AP in the final column pools the attack families against that clean capture.

| Held-out vehicle | Variant | Clean FPR | Attack-window recall | Pooled family-vs-clean AP |
| --- | --- | ---: | ---: | ---: |
| Silverado | combined | 1.17% | 0.86% | 0.265 |
| Silverado | dense | 1.79% | 0.05% | 0.153 |
| Silverado | ID | 1.08% | 2.70% | 0.267 |
| Silverado | sequence | 1.48% | 0.06% | 0.150 |
| Silverado | timing | 1.21% | 0.33% | 0.179 |
| Forester | combined | 1.23% | 20.34% | 0.469 |
| Forester | dense | 1.07% | 9.07% | 0.400 |
| Forester | ID | 1.12% | 8.58% | 0.385 |
| Forester | sequence | 1.18% | 10.68% | 0.419 |
| Forester | timing | 1.41% | 20.07% | 0.448 |
| Traverse | combined | 1.02% | 14.27% | 0.686 |
| Traverse | dense | 1.14% | 12.18% | 0.654 |
| Traverse | ID | 1.08% | 14.32% | 0.662 |
| Traverse | sequence | 1.09% | 9.37% | 0.646 |
| Traverse | timing | 1.03% | 14.10% | 0.700 |

The q99 values bring the evaluation clean-capture FPR near 1% in these files, but do not make general attack detection useful across targets. Silverado recall is 0.05–2.70%; Forester is 8.58–20.34%; Traverse is 9.37–14.32%. The previous all-variant macro recalls are 0.80%, 13.75%, and 12.85%, respectively. These cutoff choices are offline sensitivity checks, not an operational onboarding procedure.

## Attack families are not interchangeable

Some families have score separation in these captures, while most do not. The table averages across five variants, three seeds, and two directions at the target-benign q99 cutoff. Counts and prevalence describe the chosen family-positive/clean-negative case mix; they are not independent sample counts because windows overlap and files repeat across model comparisons. Clean-negative counts are rounded means over the two reciprocal directions; positive share is the mean of the per-direction fractions, not the ratio of the displayed mean counts.

| Target / family | Positive windows | Mean clean negatives | Mean positive share | Family AP | ROC-AUC | q99 window recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Traverse / systematic | 5,192 | 22,862 | 19.1% | 0.837 | 0.915 | 64.2% |
| Forester / systematic | 1,033 | 19,629 | 6.2% | 0.576 | 0.877 | 45.5% |
| Forester / fuzzing | 1,870 | 19,629 | 10.6% | 0.316 | 0.737 | 12.7% |
| Silverado / DoS | 15,678 | 46,980 | 25.3% | 0.190 | 0.243 | 0.8% |
| Silverado / force-neutral | 176 | 46,980 | 0.4% | 0.004 | 0.489 | 1.0% |

Systematic attack windows rank above clean windows in the Traverse and Forester captures, and Forester fuzzing has some score separation. This is family- and vehicle-specific evidence from already inspected files, not confirmation on independent drives. On Silverado, the DoS pooled-family AP is below that case mix's positive share and ROC-AUC is below 0.5 on average; force-neutral has only 176 positive windows across the two attack files and gives no useful separation here. No family supports a universal detector claim.

## Unfamiliar CAN IDs: an association, not a cause

Every held-out benign window in this audit contains at least one CAN ID outside its source fold's learned vocabulary. The OOV frame fractions pooled across each vehicle's two benign captures were about 13.19% for Traverse, 40.49% for Silverado, and 75.21% for Forester. These are frame shares; the 74.5–76.8% Forester figures in an earlier draft were subgroup means within OOV bins. Original-threshold clean FPR was high for several variants; target-calibrated clean FPR is reported in the table above.

That pattern does not prove unfamiliar IDs cause false alarms. There are no zero-OOV clean windows to provide a within-file control, and vehicle identity, capture conditions, score scale, and OOV share are confounded. The 0.50–0.75 bin contains one unique Silverado clean window, in silverado_benign_4. Its repetitions across seeds, variants, threshold modes, and reciprocal report directions are not additional observations. The earlier count of six was a report-aggregation error; this subgroup cannot support a stable conclusion. Numeric CAN-ID parsing and vocabulary membership also do not establish that identifiers have the same semantics across vehicles.

## Follow-up: attack-frame coverage and GEM check

A separate [coverage supplement](../runs/reports/can-loso-signal-audit-supplement-v1-20260929/summary.md) completed on 2026-09-29. It counts each prepared capture/frame and capture/window identity once, rather than multiplying observations by variants, seeds, or threshold directions. Across 40 held-out target captures, it covers 38,027,859 prepared frames and 1,188,311 overlapping windows. Capture identities can still share recorded content; these are not independent-sample counts.

Of 49,581 attack-positive windows, 25,911 contain an unfamiliar ID on an attack-labeled frame. In the other 23,670, unfamiliar IDs occur only on benign-labeled background frames. Thus whole-window unfamiliar-ID coverage cannot by itself identify which attack frames use unseen IDs.

| Target / family | Attack-positive windows | Unfamiliar ID on attack frame | Unfamiliar IDs only in benign background |
| --- | ---: | ---: | ---: |
| Traverse / systematic | 5,192 | 5,173 | 19 |
| Forester / systematic | 1,033 | 1,033 | 0 |
| Silverado / DoS | 15,678 | 15,678 | 0 |
| Silverado / force-neutral | 176 | 0 | 176 |

This sharpens the coverage description without isolating a cause: both the better-ranked systematic cases and the poorly ranked Silverado DoS case contain unfamiliar attack IDs. The supplement does not rerun scoring or alter thresholds.

The supplement also joined all 15 saved GEM results to their study ledger and verified their score-file hashes. Every run reports zero detections in the 48 windows with brake and steering tampering but no DoS. Brake and steering occur together in those same 48 windows; their denominators must not be added. This rechecks saved evidence rather than running a new GEM evaluation. It shows that training on the same vehicle's normal traffic did not by itself solve the tampering problem in that dataset.

The 40 target prepared arrays and three vocabularies matched the artifact inventories in all 45 frozen LOSO run configurations. The report records analysis-code, input, and output hashes; all 12 output-file checksums were verified. It preserves the earlier reports and the corrected one-window Silverado count.

Reproduce the supplement in a new output directory:

```powershell
.\.venv-road-gpu\Scripts\python.exe scripts\audit_can_loso_coverage.py `
  --out runs\reports\can-loso-signal-audit-supplement-v1-20260929-reproduction
```

## Decision and next research step

The subsequent planning review selected a bounded per-ID timing mechanism test on the existing ROAD split as the immediate development step. Its rationale, fixed rules, comparisons, and reporting checks are in [the next experiment brief](CAN_NEXT_EXPERIMENT.md). This uses previously inspected data; independent recordings remain necessary for later confirmation. The acquisition recommendation below describes that later evidence requirement.

This audit argues against another broad model/seed sweep on the same captures. First define the intended use as passive alerting or offline incident triage and agree on a measurable false-alert burden and acceptable missed-event rate. Then obtain benign calibration and separate attack-evaluation recordings from verified independent drives. Freeze the capture split, calibration duration and rule, alert policy, and per-family metrics before evaluating those attacks.

The clearest focused signal to replicate is systematic-attack separation on the Forester and Traverse, alongside poor transfer for other families and the Silverado DoS case. A later, controlled CAN-ID-vocabulary ablation is justified only if data collection can provide a valid within-vehicle comparison; current OOV strata cannot isolate its effect. If independent recordings do not reproduce family separation, revisit which CAN observables are actually present and suitable for passive detection before changing architecture.

## Limits and artifacts

This is exploratory offline analysis of previously inspected public CAN captures. It is not a new independent validation set, live monitor, physical attack trial, CARLA evaluation, hardware test, vehicle-safety result, or fleet-wide generalization result. No latency claim is made. Capture/session independence is undocumented. Calibration uses the full benign capture, so the analysis does not measure streaming or cold-start onboarding.

Generated report: `runs/reports/can-loso-signal-audit-v1-20260929/` with `summary.md`, `summary.json`, `summary.csv`, `run_metrics.csv`, `family_clean_metrics.csv`, `oov_capture_metrics.csv`, and `checksums.sha256`. The report contains 180 threshold/direction rows, 6,120 family/OOV rows, 3,540 capture/OOV rows, and 30 macro-summary rows. All 45 saved-score hashes matched the verified source report; no source scores or completed study artifacts were changed.

Reproduce from the repository root:

```powershell
.\.venv-road-gpu\Scripts\python.exe scripts\analyze_can_loso_signals.py `
  --root runs\can\can-train-test-set01-loso-v1-20260925 `
  --out runs\reports\can-loso-signal-audit-v1-20260929-reproduction
```

The report directory must be new or empty. The source repository was at HEAD `6431985eb43f03727ae0ca7bfe8df2c85b8c4693` on 2026-09-29 with pre-existing uncommitted changes. The analysis script and this result document are uncommitted. No commit or push was made.
