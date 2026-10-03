# Vehicle-specific benign threshold onboarding comparison

**Status:** completed post-hoc saved-score analysis, 2026-09-29. This uses the verified three-vehicle leave-one-vehicle-out (LOSO) outputs. No models were trained or changed.

## Why run this comparison?

The LOSO comparison showed that a cutoff calibrated on other vehicles' benign CAN could produce very high false-positive rates on the held-out vehicle. This follow-up asks a narrower systems question: if a vehicle can provide a benign calibration recording, does moving only the alarm cutoff to that vehicle's score distribution create a useful operating point?

That separates two failure sources. A cutoff shift can address score-scale or baseline differences. It cannot improve how well the model ranks attacks above normal traffic. The experiment therefore reuses identical model scores and compares the original source-vehicle cutoff with a target-vehicle cutoff.

## Method

For each target vehicle, each of five frozen variants (`dense`, `sequence`, `id`, `timing`, `combined`), and seeds 42, 43, and 44:

1. Use one whole target-vehicle benign capture to set a higher-method 99th-percentile threshold.
2. Apply that threshold to the other whole benign capture and to all labeled attack captures for that target.
3. Repeat in the reciprocal direction, keeping the two directions separate.
4. Compare with the original benign-source threshold from the LOSO run on the same saved model scores.

This produces 180 paired run/direction/mode rows: 3 vehicles × 5 variants × 3 seeds × 2 calibration directions × 2 threshold modes. Attack labels are used only for evaluation, never to set either threshold. The model weights, scaler, feature vocabulary, and window scores stay fixed. A decision is positive when `score > threshold`.

The clean false-positive rate (FPR) is measured on the held-out benign capture. Attack-window recall is the fraction of attack-labeled windows flagged. Attack-context FPR counts false alarms among negative windows in the target vehicle's attack captures. Attack-event recall groups positive frame timestamps that are at most one second apart and counts an event as detected if any flagged window overlaps one of its positive timestamps. False-alert episodes per hour merge overlapping flagged-window time intervals in the clean capture; this is an offline summary, not a specified live alarm latch or reset policy.

## Results

The table gives macro means across five variants, three seeds, and both reciprocal directions for each vehicle. Each vehicle/mode therefore averages 30 run-direction outcomes; it is not pooled-window performance.

| Held-out vehicle | Threshold | Clean-capture FPR | Attack-window recall | Attack-context FPR | Attack-event recall |
| --- | --- | ---: | ---: | ---: | ---: |
| Silverado | Other-vehicle benign source | 71.58% | 46.85% | 71.30% | 84.85% |
| Silverado | Target benign q99 | 1.35% | 0.80% | 1.04% | 17.58% |
| Forester | Other-vehicle benign source | 64.67% | 71.59% | 65.86% | 88.89% |
| Forester | Target benign q99 | 1.20% | 13.75% | 1.84% | 56.22% |
| Traverse | Other-vehicle benign source | 37.61% | 46.38% | 38.43% | 52.78% |
| Traverse | Target benign q99 | 1.07% | 12.85% | 1.10% | 18.54% |

Target calibration FPR was about 1% in-sample, as expected from the chosen quantile. The operationally relevant result is the other clean capture: average FPR moved close to 1% in all three vehicles, but attack-window recall fell sharply. Across these three targets, the target-specific cutoff did not make the existing scores separate benign from attacks better.

Average precision was identical before and after cutoff changes for each paired run because only the threshold changed. Macro AP was 0.063 on Silverado, 0.106 on Forester, and 0.175 on Traverse. Changing only the cutoff cannot change score ranking, but a later family-by-family saved-score audit found substantial separation for systematic attacks in some vehicle captures. That signal is family- and capture-specific and does not establish generalization; see [the family and unfamiliar-ID audit](CAN_LOSO_SIGNAL_AUDIT.md).

The result varied by model and direction, so the averages do not describe every configuration. For example, mean target-cutoff attack recall on Silverado ranged from about 0.05% for dense to 2.70% for ID-only. On Forester, it ranged from 8.58% for ID-only to about 20% for combined and timing. On Traverse, it ranged from 9.37% for sequence to about 14% for ID-only, combined, and timing. The full per-variant and per-seed values are in `summary.csv` and `run_metrics.csv`.

Under the offline merge rule above, mean false-alert episode rates after target calibration were still approximately 3,088 per hour for Silverado, 1,451 per hour for Forester, and 1,914 per hour for Traverse. These values depend on the interval-merging definition and windowing; they are not measured live alert rates. The 64-frame windows overlap at a 32-frame hop, so window observations are correlated.

Target-cutoff recall was concentrated in a few labeled families. Macro per-family attack-window recall was 0.80% DoS, 0.97% force-neutral, 1.12% RPM, and 0.60% standstill on Silverado. Forester recall was 45.48% systematic and 12.68% fuzzing, with the remaining listed families at 0.31% or lower. Traverse recall was 64.21% systematic and 3.01% speed; each remaining listed family was at or below 0.97%. See `family_metrics.csv` for counts and every model/seed/direction.

Three-seed variability is not drive-to-drive uncertainty. Across model/direction groups, the largest sample standard deviation was 0.82 percentage points for clean FPR and 5.88 points for attack-window recall on Silverado, 0.35 and 0.95 points on Forester, and 0.17 and 0.71 points on Traverse. With only two benign files per vehicle, these seed spreads cannot establish calibration stability across collection sessions.

## Interpretation and next research decision

This is useful evidence about where to look next: vehicle-specific calibration can control the measured clean-window FPR on these files, but it does so by suppressing most attack detections for two vehicles and still leaves weak event recall. More architecture or optimizer tuning on these same files would not establish whether onboarding works outside this already-inspected data.

The next high-value step is to define and preregister a realistic onboarding protocol, then obtain benign calibration and separate evaluation recordings from verified independent drives. Freeze the calibration duration, cutoff rule, alert policy, attack-family metrics, and acceptable miss/false-alarm tradeoff before examining the held-out attacks. If the recordings cannot be verified as distinct drives, report them as captures rather than independent sessions. This should precede another broad model sweep.

These are exploratory offline results on previously inspected public CAN captures. The original LOSO split and its target captures were already used in development; the reciprocal directions are sensitivity checks, not new independent confirmation. The target q99 is computed from the full calibration capture before evaluation of another full capture; this does not measure a streaming or cold-start calibration procedure. The data files do not document trip/session independence. No live hardware, CARLA, end-to-end monitor, physical attack, vehicle-safety, or fleet-wide validation is established.

## Artifacts and reproduction

The analyzer verifies the completed LOSO report covers all 45 runs and 15 summaries, checks the source-calibration cutoff and saved flags, and checks every reused test-score file against its verified SHA-256. It writes per-run, per-family, per-capture, and macro-summary tables with checksums. The verified LOSO source report and model artifacts remain unchanged.

```powershell
.\.venv-road-gpu\Scripts\python.exe scripts\analyze_can_loso_onboarding.py `
  --root runs\can\can-train-test-set01-loso-v1-20260925 `
  --out runs\reports\can-loso-onboarding-v1-20260929
```

The report output directory must be new or empty. Detailed generated results are local under `runs/reports/can-loso-onboarding-v1-20260929/`; see its `summary.md`, `summary.csv`, `run_metrics.csv`, `family_metrics.csv`, `capture_metrics.csv`, and `checksums.sha256`.

The source repository was at HEAD `6431985eb43f03727ae0ca7bfe8df2c85b8c4693` on 2026-09-29, with pre-existing uncommitted changes. The analyzer and this document are also uncommitted. No commit or push was made.
