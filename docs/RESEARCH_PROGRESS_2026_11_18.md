# CAN detection research update, November 18, 2026

This November 18 update records the reverse-light experiments through 022. The field score detected nearly all changed reverse-light frames but raised too many alarms on legitimate ON frames. The whole-detector recall and F1 targets remained unmet.

The committee version and defense slides are available in the [final project materials](../README.md#final-report-and-presentation).

## November 18 reports and evidence

- [Professor-facing draft, 11 pages](../research/reports/Paul_Mitchell_Draft.pdf)
- [Full report, 14 pages](../research/reports/Paul_Mitchell_Full_Report.pdf) and [editable manuscript](../research/reports/Paul_Mitchell_Full_Report.md)
- [Separate experiment matrix](../research/reports/Experiment_Matrix.pdf), covering the proposal comparison, precursor studies, and experiments 001 through 022
- [Numerical results and method specifications](../research/evidence/update-20261118/README.md)
- [Field-diagnostic source modules](../research/autonomous_detector/field_diagnostics/README.md)

The shorter draft includes the supporting metrics and focal-method appendix. The full report also includes the three-page experiment matrix. Figures explain configuration performance, the engineering decisions, the coolant matched control, and the reverse-light cutoff conflict. Supporting plots show fuzzing contrasts and precision-recall curves.

## Completed findings

| Comparison | Observed result | Interpretation |
| --- | --- | --- |
| Five configurations, two datasets, three seeds | ID mean attack-window recall was 94.42% on Car Hacking and 31.38% on ROAD. Clean-window FPR was 0.85% and 13.73%, respectively. | The leading mean recall configuration had a much greater clean burden on ROAD. Separate fitting and calibration were used for each dataset. |
| Timing versus Sequence on fuzzing | Mean recall changed by +0.72 percentage points on Car Hacking and -11.46 points on ROAD. | The direction of this configuration comparison did not repeat across datasets. Inputs, objective, and capacity differences limit causal attribution. |
| Experiment 009 operational score-or-warning rule | 83.77% original-family macro recall, 91.42% clean-window FPR, and 19.19% Full32 F1. Its decisions equaled warning-only decisions. | The high recall did not establish useful prediction. Full fitting counts resolved support deficits for only 95,321 of 1,377,119 examined clean bit/state occurrences, or 6.92%. |
| Experiment 019 matched coolant scores | Joint-byte score detected 43/43 target frames, including the nested 33/33 sustained frames. The control with identical fitted bit marginals detected 0/43. Joint score had 0/44,367 matching clean crossings. | Individually observed bits did not preserve the absence of their joint byte pattern in the selected fitting sample. The attack targets came from one original capture. |
| Experiment 020 frozen prior-relative reverse-light score | Detected 5,476/5,476 OFF and 7,986/8,032 ON targets. Every clean ON stratum failed the 1% component criterion. | Strong target recall and pair ordering did not produce acceptable clean-state behavior. |
| Experiment 021 input coverage | Zero exact input-key matches between 10,833 legitimate and 8,032 forged ON observations. Individual age-bin coverage was high. | Continuous input coordinates can distinguish otherwise similar observations. The result leaves joint input coverage and practical separability unresolved. |
| Experiment 022 cutoff bound | Any strict cutoff satisfying all four recall requirements would flag at least 76/7,245 long-drive ON observations, exceeding the integer allowance of 72. The dynamometer ON bound was 4/9. | A shared cutoff on this frozen score cannot meet the specified recall and clean-state gates on the observed populations. |

Experiment 020 reuses the frozen logistic predictor from 007 and scores contextual negative log probability relative to its fitting marginal. This differs from the full-predictor score examined in 018. Experiment 022 uses the same score and populations to establish a retrospective feasibility bound. It does not select a new operating point.

ROAD results informed later engineering decisions, and derived captures share lineage with originals. These follow-ups remain development evidence. The coolant result is local to the tested field and recordings. A combined detector would require its own calibration and evaluation across legitimate operating states and reserved captures.

The report includes the 30 principal run records, all proposal metrics, per-family and subgroup outcomes, clean false-alert episodes and occupancy, and the distinction between historical and aligned evaluation populations. The experiment matrix records negative, pretest, and incomplete trials alongside completed evaluations.

## Inspection

The evidence directory includes the ten distribution attachments embedded in the report, selected method specifications, the 021 scientific summary, and a manifest of file identities. Machine-local path columns are omitted from the run and family CSV distribution copies. Numerical rows retain their recorded values. The manifest records original source hashes and transformations.

The source modules support inspection of the frozen score definition, opportunity accounting, context representation, and exact input keys. The standard-library fixture can be run from the repository root.

```powershell
python -B research/autonomous_detector/field_diagnostics/fixture_context_transport_020_v2.py
```

This fixture checks constructed cases. The actual-recording findings above come from the retained experiment records and within-project replay checks. Independent laboratory replication and reserved-capture confirmation remain open.

## Dataset sources

Car Hacking provides the initial attack-family comparison. ROAD adds targeted manipulation, additional legitimate operating conditions, and derived masquerade stress cases. Models were fitted separately on each dataset. The report explains capture selection, the shared-tail handling in Car Hacking, ROAD labeling, and the 22-window continuity crosswalk.

- [Car Hacking dataset](https://ocslab.hksecurity.net/Datasets/car-hacking-dataset)
- [ROAD dataset paper](https://doi.org/10.1371/journal.pone.0296879)
- [ROAD dataset release](https://zenodo.org/records/10462796)
