# ROAD per-ID timing v2 results

Evaluation completed 2026-09-29 on the previously inspected ROAD capture split. This is a fixed source-interpretation comparison, not new independent validation.

## Decision

Excluding ROAD's anonymized filler ID 0xFFF removes the specific source-semantics confound found in the first timing pilot. It does not make the timing detector effective at the frozen operating point. Parsing timestamps as exact integer microsecond ticks produced the same discrete held-out decisions as prepared float timestamps. The experiment therefore does not justify more threshold optimization on the same ROAD split.

## Protocol and checks

The comparison retained the 64-frame window, 32-frame hop, 100-interval per-ID support minimum, one-second gap reset, per-ID training median, maximum frame score per window, q99 higher calibration, and strict score-greater-than-cutoff rule.

- A uses the saved v1 profile and cutoff.
- B excludes only ID 0xFFF from per-ID fitting and timing scores. Its rows remain in bus chronology, gap tracking, windows, and exposure.
- C uses the same exclusion as B, but converts raw decimal timestamps to integer microsecond ticks before differencing. The reader checked source row order, timestamp parse equivalence, CAN ID, DLC, and payload against the prepared rows.
- B and C use seven benign training captures and two separate benign calibration captures. Their q99 cutoffs were saved before the evaluator read attack intervals or prepared test labels.
- The evaluator checked 15 entries and five summaries in the completed study ledger, matching dataset hashes across saved timing-GRU seeds 42, 43, and 44, all 41 source and prepared capture hashes, and all 32 historical v1 per-capture decisions.
- The final output has 96 condition/capture rows, 87 event rows, 78 target-frame rows, 39 paired-capture comparisons, 18 family rows, 98 input provenance entries, including code and test hashes, and 11 checked output files. See the report folder for the checksum list.

## Measured results

| Condition | Calibration cutoff | Calibration false alerts | Clean test FPR | Attack positive-window recall | Negative-context FPR in attack captures | Event hits | Labeled target-ID frame crossings |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen v1 | 0.999842548 | 241 / 62,387 (0.386%) | 1,106 / 334,938 (0.330%) | 134 / 47,537 (0.282%) | 192 / 54,496 (0.352%) | 24 / 29 | 0 / 61,458 |
| Filler-excluded float | 0.937069155 | 623 / 62,387 (0.999%) | 2,163 / 334,938 (0.646%) | 154 / 47,537 (0.324%) | 154 / 54,496 (0.283%) | 17 / 29 | 5 / 61,458 |
| Filler-excluded exact ticks | 0.937069088 | 623 / 62,387 (0.999%) | 2,163 / 334,938 (0.646%) | 154 / 47,537 (0.324%) | 154 / 54,496 (0.283%) | 17 / 29 | 5 / 61,458 |

Clean FPR uses negative windows from the three benign held-out captures. Negative-context FPR is a separate calculation over negative-labeled windows inside attack captures. Attack recall uses all positive-labeled windows. Calibration used two benign captures; the q99 rule does not establish that its alert burden is operationally acceptable.

The B and C confusion counts match in every one of the 32 test captures. Their cutoffs differ by about 0.000000067, but exact timestamp arithmetic did not change any window decision.

### Attack family breakdown

The table compares B and C; their family counts and rates are identical.

| Family | Captures | True positives / positive windows | Unconditional recall | Negative-context false positives / windows |
|---|---:|---:|---:|---:|
| Correlated signal | 6 | 26 / 8,379 | 0.310% | 0 / 3,487 |
| Fuzzing | 3 | 22 / 483 | 4.555% | 12 / 2,478 |
| Maximum engine coolant temperature | 2 | 10 / 172 | 5.814% | 12 / 3,694 |
| Maximum speedometer | 6 | 16 / 17,872 | 0.090% | 42 / 17,557 |
| Reverse light off | 6 | 4 / 8,363 | 0.048% | 28 / 10,730 |
| Reverse light on | 6 | 76 / 12,268 | 0.619% | 60 / 16,550 |

The source-aware rule performs unevenly across the labeled families. The larger recall values for fuzzing and coolant-temperature captures are based on relatively small positive-window denominators and do not establish broad attack coverage.

### Calibration and attribution

At the v1 cutoff, filler ID 4095 (0xFFF) appeared among the maximum-score IDs in 9,739 of 9,741 calibration windows at or above the cutoff, and in 239 of 241 windows strictly above it. B and C exclude that merged filler stream. After exclusion, decimal ID 778 appeared among the maximum-score IDs in 554 of 623 calibration windows at or above the new cutoff, and in 552 of the 623 strictly above. Tied maxima can be attributed to multiple IDs, so these per-ID owner counts are not disjoint categories.

The source-aware conditions had zero supported IDs whose threshold-implied interval gap was below the paper's stated 100-microsecond timestamp accuracy; v1 had 77. Exact source arithmetic improves numerical fidelity only. It does not improve the physical precision of these recordings.

The five B/C target-ID frame crossings are a frame-level diagnostic. They are not five independently confirmed attack detections or successful interventions.

### Corrected event delay

Delay is earliest hit-window end minus the first positive frame in the whole annotated event. It does not measure scoring time, alert delivery, end-to-end response, or vehicle reaction.

| Condition | Hit events with delay | Median | 90th percentile | Maximum |
|---|---:|---:|---:|---:|
| Frozen v1 | 24 | 2.439 s | 10.013 s | 13.482 s |
| Filler-excluded float | 17 | 0.698 s | 32.815 s | 58.668 s |
| Filler-excluded exact ticks | 17 | 0.698 s | 32.815 s | 58.668 s |

The earlier v1 event-delay values used a local positive frame within each hit window and should not be read as event-onset delay. Historical artifacts remain unchanged; the new events.csv uses the corrected definition.

## Interpretation and next step

This resolves the narrow question about ROAD's 0xFFF handling and timestamp arithmetic. It does not rescue the timing detector: the source-aware conditions raise clean test FPR from 0.330% to 0.646%, while attack-window recall only moves from 0.282% to 0.324%, and annotated event hits fall from 24/29 to 17/29.

Decimal ID 778 now dominates the calibration tail. Before proposing another per-ID calibration rule, define the required false-alert budget and tolerated missed-event rate, then inspect that ID's benign-only interval distribution. The stronger next research step is the planned provenance and partition review of CAN-MIRGU, followed by a frozen held-out evaluation only if genuinely separate sessions can be established. Do not tune against ROAD's held-out attack outcomes.

## Reproduction

From the repository root in PowerShell, use a fresh output folder:

~~~~powershell
.\.venv-road-gpu\Scripts\python.exe -B -m scripts.evaluate_road_per_id_timing_v2 --out runs\reports\road-per-id-timing-v2-reproduced
~~~~

The evaluator checks the raw source rows against prepared captures, so this CPU analysis takes longer than just rescoring prepared windows. It does not train neural models.

The raw per-window score vectors are not retained; saved evidence includes per-capture confusion counts, event rows, target-frame statistics, and family summaries. Family aggregation and corrected event-delay reporting were added after capture scoring finished; the scoring conditions, cutoffs, and held-out decisions did not change.\n\nThe source HEAD during evaluation was 6431985eb43f03727ae0ca7bfe8df2c85b8c4693. The working tree was dirty with 67 status entries at run time; the result summary records a status digest. No commit was created, and previous project edits and v1 artifacts were preserved.

## Scope and evidence

This analysis uses offline recorded public ROAD CAN from one previously inspected vehicle. It is not live hardware, CARLA, cross-vehicle validation, a real-time monitor benchmark, vehicle-safety validation, or fleet validation. No neural models were trained and no latency was measured.

The [checksummed result packet](../runs/reports/road-per-id-timing-v2-20260929-final/report.md) contains capture- and family-level metrics, corrected event details, target-frame distributions, paired-capture comparisons, frozen calibration artifacts, input hashes, and output checksums. The [implementation plan](ROAD_TIMING_V2_PLAN.md) records the pre-analysis decisions and limits.
