# Frozen-density mixture: November 5, 2026

The earlier byte model assigned the same score to a missed coolant case and legitimate cases. Their projected bit probabilities differed, so the next controlled change uses that distinction in the score while preserving the original model. One fixed mixture is compared with the native mean-NLL score and a factorized control. No architecture or cutoff sweep is involved.

The original-control implementation matched all 174,602 selected parity samples exactly in F32. Those samples came from an existing fitting-shard selection, not the original byte model's complete training selection. Qualification took 96.08 elapsed seconds and 81.80 CPU seconds, peaking at about 90 MiB. This verifies implementation agreement, not full-pipeline latency.

Both original benign calibration captures are complete: 1,996,476 frames and 62,387 valid windows. Processing took 220.27 elapsed seconds and 218.84 CPU seconds, with a 106,569,728-byte peak working set. A separate decoder checked every saved score and status and independently recomputed the pooled higher99 cuts, including ties.

| Fixed arm | F32 threshold | Calibration windows strictly above |
|---|---:|---:|
| Mixture M |4.017063617706299|586|
| Native mean-NLL A |6.136118412017822|28|
| Factorized F |16.89419937133789|612|

An important concern remains: 35,138 of the 62,387 calibration windows contain unresolved parent-state evidence. Their finite fallback scores were included when calibrating, and their warnings remain visible. Low nominal alarm counts cannot be used to dismiss that coverage problem.

The complete clean test has now finished and failed its frozen gate. All three captures and all 334,916 valid windows were retained. The table separates ordinary score alarms from conservative warnings about unresolved states. Suppressing those warnings would incorrectly turn unsupported traffic into healthy negatives.

| Clean capture | Valid windows | M score alarms | A score alarms | M alarms or warnings | M warning episodes | Occupied valid exposure |
|---|---:|---:|---:|---:|---:|---:|
|ambient_dyno_drive_benign_anomaly|24,104|29|65|19,282|2,477|91.33%|
|ambient_highway_street_driving_diagnostics|35,147|3,046|1,093|35,147|1|100.00%|
|ambient_highway_street_driving_long|275,665|20,326|17,550|275,665|9|100.00%|

M and the native A control both have 330,094 operational false-alert windows, so there is no pooled improvement. Every unresolved window carries the zero-active-parent cause. The two on-road captures remain in warning throughout their valid exposure. A small episode count can therefore mean continuous warning, not low alarm burden.

The nominal score also regresses: M alarms in 23,401 clean windows versus 18,708 for A. Even an invalid view that ignored every unresolved warning would cap original19 F1 at 67.67% for M, assuming perfect recall. Coverage alone therefore cannot be presumed to explain or repair the failed scoring objective.

With those clean false positives alone, even perfect attack recall and no other false positives would cap positive-class F1 at 12.92% for original19 and 22.36% for full32. These are necessary upper bounds, not measured attack F1. There is no reason to spend another attack evaluation on this fixed point. The exact candidate is closed without a cutoff or weight rescue.

The full clean run took 1,272.27 elapsed seconds and 1,233.86 CPU seconds, peaking at 351,154,176 bytes. A separate 31.63-second audit independently checked all 10,718,186 original timestamps and labels, canonical validity, 1,004,748 saved F32 values, 334,916 statuses, confusion counts, gate arithmetic and interval unions. It did not rerun the model or independently reconstruct per-frame U or R witnesses. Episodes merge touching or overlapping valid-window time spans; occupancy uses their union as its denominator. This convention is explicitly separate from older episode conventions.

The next mechanism question is whether the original training selection discarded normal states that exist in the seven full fitting recordings. That census must use the actual r2 selection, not the smaller parity sample, and query calibration/clean data without adding their observations to training counts. Available parent support is not proof of a good predictor. A matched full-count estimator would be justified only if the support check shows a plausible recovery path.

The simultaneous original-family macro recall and original/full-cohort recall/F1 targets remain unmet. Exposed ROAD is development evidence. No detector is promoted. [Source kernels](../research/autonomous_detector/exp014/README.md) and [compact evidence](../research/evidence/frozen-mixture-20261105/summary.json) preserve the completed comparison. All prior experiments and original artifacts remain available.
