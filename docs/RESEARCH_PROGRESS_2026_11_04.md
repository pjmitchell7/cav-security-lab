# CAN detection research update - November 4, 2026

The original study has 30 saved runs: five configurations, two separately fitted datasets and three seeds. Later engineering has not established a successful improved detector. The field-specific scoring test is complete. It recovered the tested reverse-light targets at the fixed point, but missed coolant targets and failed three clean-component checks; it was not adopted.

## Findings from the proposal comparison

- **Configuration comparison:** CAN-ID representation had the highest aggregate recall on both datasets. Its mean recall was 94.416% on Car Hacking and 31.378% on ROAD, while standalone clean-holdout FPR was 0.852% and 13.731%, respectively. These are associations between configurations that also differ in loss, dimensions and capacity, rather than a causal estimate of the ID embedding alone.
- **Attack differences:** strong performance on fuzzing does not establish reliable targeted-payload detection. Family and original/derived results must remain separate.
- **Cross-dataset reproduction:** timing versus sequence fuzzing recall increased from 99.243% to 99.958% on Car Hacking, but decreased from 94.962% to 83.506% on ROAD. The direction did not reproduce on these splits. Three seeds describe fitting variability, not independent recording uncertainty.

Thresholds used a nominal 1% benign-calibration target. Test FPR was not held equal retrospectively. These results are recorded at frozen calibration operating points. The [330 per-seed metric rows](../research/evidence/update-20261104/proposal-per-seed-metrics.csv) retain the recorded values while omitting machine-specific source paths.

## Later engineering results

The [numeric summary](../research/evidence/update-20261104/progress-summary.json) records the source filenames and hashes for the following figures. They are different experiments and metric populations, not a continuous accuracy-improvement series.

| Round | Original-six macro recall | Original19 F1 | Full32 F1 | Main finding |
|---|---:|---:|---:|---|
| 001 raw context, three-seed mean | 50.95% | 7.87% | 8.52% | Clean time occupancy 93.05% |
| 001 decoded own history, three-seed mean | 51.45% | 10.28% | 17.45% | Clean time occupancy 77.63% |
| 001 decoded other-message context, three-seed mean | 51.59% | 9.27% | 15.91% | Clean time occupancy 82.67% |
| 006 joint-byte candidate | 35.93% | 24.55% | 17.52% | Worse F1 and false-alert behavior than its matched control |
| 009 learned score only | 42.19% | 8.62% | 15.02% | Clean-window FPR 83.51% |
| 009 learned score plus warnings | 83.77% | 11.49% | 19.19% | Equals warning-only alarms; clean-window FPR 91.42%, time occupancy 96.09% |

Original19 includes 16 original attack captures and three clean captures. Full32 adds 13 derived variants with shared lineage. Macro recall weights the six original attack families equally. F1 uses all applicable positive and negative windows, including benign background in attack captures. Clean-window FPR uses standalone clean captures. Time occupancy is the duration covered by merged alarms, not a window count.

Round 009 processed 13,984,650 source frames and 436,949 valid windows. It had zero learned target-score crossings on 13,508 qualified reverse-light and 43 qualified coolant attack-positive opportunities. Window overlap is therefore insufficient evidence of manipulated-field recovery.

Rounds 002 and 003 failed their required capability checks before attack testing. The ensemble round 004 and raw-transition round 005 retain unfinished evaluation work; they are not completed detection results. Round 007 failed its whole-benign prediction generalization check, and round 008 failed its prediction/weak-state fitting checks. The [completed numeric diagnostic](DETECTOR_PREDICTIVE_TRANSPORT_2026_11_04.md) rejected all three tested Gaussian byte/word encodings on its four whole benign held-outs, without measuring attack recall or F1.

## Completed field-specific test

Round 012 reuses fixed predictors for the reverse-light field and coolant byte. It compares full context with metadata-only prediction, fitting priors and a causal previous-value control. Numerical cutoffs use only two complete benign calibration recordings: 1,996,476 frames, including 91,793 opportunities with the relevant CAN IDs.

The calibration check reconstructed saved pooled order statistics, counts and mask/joint summaries. The full 32-capture replay then completed in 824.438 elapsed seconds. A separate saved-evidence check reconstructed mask/witness counts and strict decisions; source and acceptance records agree. These checks did not independently replay every raw-model prediction, event membership or timestamp-based episode/delay calculation.

| Original attack family | Confirmed target crossings | Recovery at the fixed local point |
|---|---:|---:|
| Reverse light off | 5,476 / 5,476 | 100% |
| Reverse light on | 8,032 / 8,032 | 100% |
| Maximum coolant temperature | 0 / 43 | 0% |

Sustained-positive counts were 5,174/5,174, 7,731/7,731 and 0/33, respectively. These are target-message opportunities, not whole-detector window recall or F1. Metadata/prior controls did not match the reverse-field recovery, but the exact diagnostic still failed.

Clean component burden exceeded its frozen 1% research criterion in three cases: reverse ID208 at 3,462/46,995 (7.3667%) on the diagnostics capture and 6,763/368,918 (1.8332%) on the long drive, and coolant ID1255 at 72/4,699 (1.5322%) on diagnostics. The other three component/capture checks passed. There were no unresolved cases in these six checks. These denominators are matching-ID opportunities, not all CAN frames or clean windows.

The result establishes useful conditional reverse-field evidence in this development test, while normal-condition portability and coolant detection remain unsolved. It does not prove that a global threshold alone caused earlier misses. The exact local-calibration branch is closed without threshold retuning or whole-detector promotion. The next decision is to identify a separating causal observation or a specific normal-state failure before choosing another architecture; adding current-message companions was already tried in earlier rounds and is not a new idea by itself.

The diagnostic measures target-field recovery on attack-positive matching-ID opportunities and reports unresolved cases explicitly. Conservative clean focal burden counts crossings plus unresolved cases over all matching-ID opportunities in each clean capture. Its narrow research criteria do not substitute for full-population recall/F1 or a practical deployment alert budget.

Predictors and numerical thresholds use benign traffic. Earlier ROAD attack results nevertheless informed design choices and case selection, so the later ROAD findings are development evidence, not untouched confirmation. Decoder-assisted round 001 uses an externally supplied decoder informed by overlapping recordings and remains a diagnostic track.
