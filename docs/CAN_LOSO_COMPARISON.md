# Multi-vehicle leave-one-vehicle-out CAN comparison

## Question

The frozen Impala-only detector had no useful operating point on Silverado,
Forester, and Traverse captures: some variants kept false alarms low while
missing most labeled attack windows, while others caught attacks but also
flagged most benign windows. This development study asks whether benign CAN
traffic from several vehicles changes that tradeoff on a vehicle excluded from
fitting and calibration.

## Fixed design

The experiment uses the pinned DTU `can-train-and-test` source revision and the
existing 64-frame window / 32-frame hop protocol. It has three folds, one each
for the 2016 Chevrolet Silverado, 2017 Subaru Forester, and 2011 Chevrolet
Traverse. A fold puts both clean captures and all available labeled attack
captures for its target vehicle in the test split. The other three vehicles'
benign captures are split chronologically 60% fit, 20% calibration, and 20%
source-normal holdout. Attacks from those non-target vehicles are omitted.
Vocabulary and feature scaling are fit only on the benign fit portions, and the
threshold is frozen at the project's existing 99th-percentile calibration rule.

The comparison uses five fixed variants (`dense`, `sequence`, `id`, `timing`,
and `combined`), seeds 42, 43, and 44, 30 epochs, batch size 256, and learning
rate 0.001. Each fold is trained sequentially from a hash-verified copy of the
source. The per-fold manifest and prepared artifact hashes, launcher state,
study ledger, metrics, and scored windows remain under the ignored `runs/` and
`data/` directories.

## Interpretation limits

This is exploratory development evidence. The selected public captures were
already inspected in earlier project work, and the source does not establish
that its files are independent trips or collection sessions. It is not a new
untouched confirmatory test. The dataset covers only four named vehicles and
three target vehicles with both clean and attack captures. Model seeds measure
training variation, not additional vehicles or independent drives.

This is offline analysis of recorded CAN data. It does not demonstrate
hardware-CAN performance, end-to-end monitor latency, CARLA integration,
physical attack feasibility, vehicle safety, or fleet-wide generalization.
False-positive rates are reported separately for target clean captures,
negative windows inside target attack captures, and source-vehicle normal
holdout windows. Attack recall counts a window as positive when any frame in
that 64-frame window carries the source attack label; overlapping windows are
not independent observations.

## Reproduction

From the repository root, prepare and run the complete comparison with:

```powershell
.\.venv-road-gpu\Scripts\python.exe -m scripts.run_can_loso_comparison `
  --out runs\can\can-train-test-set01-loso-v1-YYYYMMDD --device cuda --run
```

The output must be a fresh directory. The command creates each fold manifest,
checks source-file hashes, prepares its inputs, runs 15 fits, verifies the
frozen source copy, and records progress in `orchestrator.json`. A failed fold
is preserved and is not automatically restarted. Once all folds complete,
summarize them with:

```powershell
.\.venv-road-gpu\Scripts\python.exe -m scripts.summarize_can_loso_comparison `
  --root runs\can\can-train-test-set01-loso-v1-YYYYMMDD `
  --out runs\reports\can-train-test-set01-loso-v1-YYYYMMDD
```

The summary checks score/label alignment, target exclusion, benign-only
calibration, and the saved Impala-only baseline artifacts. It produces paired
baseline-to-multi-vehicle metrics on the same target captures and seeds, plus
per-capture and per-family CSVs. The old test captures have already been
inspected, so paired results remain exploratory.

## Results

The comparison completed and the saved artifacts were checked on 2026-09-25.
The verifier reports `verified_completed`: 45/45 model-seed runs and 15/15
model summaries, with the prepared inputs, frozen source copies, score/label
alignment, calibration thresholds, and output hashes accounted for. The study
used three folds, five variants, seeds 42/43/44, and 30 epochs per run. The
machine recorded for the study was Windows 11 with an NVIDIA GeForce GTX 1660
Ti and CUDA requested.

The Forester fold was interrupted by host power loss after fitting. Its original
launcher and child exit codes are unknown (`null`), not successful. Recovery
used the saved checkpoint and verified frozen source to reproduce benign
calibration scores before scoring the held-out test set; the recovery process
exited 0 and verified the source snapshot remained unchanged. The Silverado and
Traverse original launchers and children exited 0. No fold was restarted or
overwritten.

The table reports means and sample standard deviations over the three seeds.
Attack-context FPR counts negative windows only within the target vehicle's
attack captures. Clean FPR uses its separate clean captures. Windows contain
64 frames with a 32-frame hop, so neighboring windows overlap by half and are
not independent samples.

| Held-out vehicle | Variant | Attack-capture precision | Attack recall | Attack-context FPR | Clean-capture FPR |
| --- | --- | ---: | ---: | ---: | ---: |
| Silverado (2016) | dense | 1.11% ± 0.10% | 6.72% ± 0.78% | 54.44% ± 1.66% | 56.46% ± 1.71% |
| Silverado (2016) | sequence | 2.17% ± 1.10% | 23.46% ± 13.22% | 94.62% ± 5.82% | 94.82% ± 5.56% |
| Silverado (2016) | id | 8.37% | 100.00% | 100.00% | 100.00% |
| Silverado (2016) | timing | 4.78% ± 0.51% | 4.08% ± 0.62% | 7.42% ± 0.59% | 6.85% ± 0.54% |
| Silverado (2016) | combined | 8.37% | 100.00% | 100.00% | 100.00% |
| Forester (2017) | dense | 1.89% ± 0.01% | 87.29% ± 1.37% | 90.41% ± 0.93% | 87.64% ± 1.00% |
| Forester (2017) | sequence | 2.62% ± 0.27% | 51.35% ± 6.03% | 38.66% ± 8.28% | 31.30% ± 8.83% |
| Forester (2017) | id | 1.96% | 100.00% | 100.00% | 100.00% |
| Forester (2017) | timing | 63.75% ± 18.15% | 19.31% ± 0.31% | 0.25% ± 0.16% | 0.25% ± 0.17% |
| Forester (2017) | combined | 1.96% | 100.00% | 100.00% | 100.00% |
| Traverse (2011) | dense | 14.04% ± 1.11% | 18.24% ± 0.57% | 6.00% ± 0.70% | 6.22% ± 0.72% |
| Traverse (2011) | sequence | 8.42% ± 0.13% | 26.30% ± 0.26% | 15.27% ± 0.38% | 16.49% ± 0.30% |
| Traverse (2011) | id | 5.07% | 99.94% ± 0.10% | 99.97% ± 0.06% | 99.97% ± 0.06% |
| Traverse (2011) | timing | 39.03% ± 1.48% | 14.13% ± 0.07% | 1.18% ± 0.08% | 1.07% ± 0.06% |
| Traverse (2011) | combined | 5.36% ± 0.27% | 73.28% ± 14.54% | 69.71% ± 16.97% | 65.18% ± 17.90% |

This does not yield one convincing detector tradeoff across vehicles. The
ID-only model caught nearly every attack window on each target, but also flagged
essentially all target negative windows. Timing had much lower false-positive
rates on Forester and Traverse, with attack recall of 19.31% and 14.13%; on
Silverado it recalled 4.08% and its attack-context FPR was 7.42%. High recall
alone therefore overstates usefulness. For example, target-all precision /
recall / FPR for timing was 3.30% / 4.09% / 7.23% on Silverado,
60.82% / 19.31% / 0.25% on Forester, and 37.21% / 14.13% / 1.17% on Traverse.
Target-all values and per-seed detail are in the vehicle summary CSV.

The threshold is selected to target a 1% FPR on benign calibration traffic;
measured calibration FPR is 1.00% for each model/vehicle summary. That is not
the held-out result: source-vehicle benign holdout FPR ranges from 0.60% to
1.45%, while target clean-capture FPR ranges as high as 100%. This gap is
evidence of substantial domain shift in these captures, not a calibrated
operational false-alarm guarantee.

Family and capture breakdowns show additional unevenness. On Silverado, dense
DoS recall averages 2.8% while it detects 51.3% of force-neutral, 52.2% of RPM,
and 63.4% of standstill positive windows; ID and combined reach 100% across
those families while retaining the saturated negative-window FPR. On Traverse,
timing recall is 14.1% overall but ranges from near zero for several families
to 70.1% for systematic attacks. Across target captures, recall and
attack-context FPR also vary considerably within the same model. Consult the
[family metrics](../runs/reports/can-train-test-set01-loso-v1-20260925/family_metrics.csv)
and [per-capture metrics](../runs/reports/can-train-test-set01-loso-v1-20260925/capture_metrics.csv)
before interpreting an aggregate. The
[paired report](../runs/reports/can-train-test-set01-loso-v1-20260925/summary.md)
and [vehicle/model summary](../runs/reports/can-train-test-set01-loso-v1-20260925/vehicle_model_summary.csv)
compare these results with saved Impala-only weights and thresholds on the same
captures and seeds. Adding benign training vehicles improved some FPRs but
often reduced recall; it did not consistently solve transfer.

Batch-one model-forward median / p95 latency ranges from 0.961 / 1.070 ms to
3.681 / 4.299 ms across model/vehicle pairs. This times the model forward pass
only; it excludes CAN parsing, feature construction, data transfer, buffering,
and alert delivery, so it is not end-to-end monitor latency.

Timestamp ordering follows each capture's manifest bound: the Silverado fold
has 10 captures bounded at 1 ms and 6 at 6 ms; Forester has 2 at 1 ms and 18 at
6 ms; Traverse has 2 at 1 ms and 20 at 6 ms. The 6 ms bound accommodates the
largest observed source backstep; bounded reordering does not establish clock
accuracy. The source also contains repeated normal prefixes in attack files:
earlier row comparison found the first 50,000 `(CAN ID, payload, label)` rows
match for Silverado `rpm-4` / `standstill-4`, and 4,528 rows match for
`rpm-3` / `standstill-3`, ignoring timestamps. This further limits treating
captures and windows as independent evidence.

The verified report was generated from source revision
`6431985eb43f03727ae0ca7bfe8df2c85b8c4693`; its study-manifest digest is
recorded in `summary.json`. See the reproduction commands above and the linked
CSV/Markdown reports for the full per-seed and per-capture values. These results
are exploratory offline analysis of previously inspected public recorded-CAN
captures. They are not CARLA, hardware-CAN, end-to-end monitoring, physical
attack, vehicle-safety, or fleet-wide validation.
