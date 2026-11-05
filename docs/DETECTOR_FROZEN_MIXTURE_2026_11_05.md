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

The next test processes all three complete clean captures at these frozen thresholds. It must retain all 334,916 valid windows, report false alerts and occupied time, avoid regression on each capture, and improve the pooled operational count. The conservative false-positive burden must also leave a mathematical possibility of exceeding 70% positive-class F1. Only a passed clean gate justifies scoring all 29 attack captures at the same operating point. A failed gate closes this exact candidate and leads to a mechanism review, without a test-tuned rescue.

The simultaneous original-family macro recall and original/full-cohort recall/F1 targets remain unmet. Exposed ROAD is development evidence. No detection improvement, causal target detection, independent raw-prediction replay or deployment readiness is claimed.

[Source kernels](../research/autonomous_detector/exp014/README.md) and [compact evidence](../research/evidence/frozen-mixture-20261105/summary.json) preserve the measured checkpoint. All prior experiments and original artifacts remain available.
