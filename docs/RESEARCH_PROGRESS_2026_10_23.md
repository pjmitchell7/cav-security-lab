# Research checkpoint — October 23, 2026

The project remains an offline CAN intrusion-detection study. CARLA is separate. Autonomous experimentation is paused at the researcher's request; this publication does not restart it.

## Completed comparison

Three candidate approaches were trained with seeds 42, 43 and 44: raw-bit context, decoded own-history prediction, and decoded cross-message context. The preserved original combined detector (seed 42) is the reference.

| Approach | Original-family macro recall | Positive-class F1 | Clean exposure in alarm |
| --- | ---: | ---: | ---: |
| Original combined reference, seed 42 | 35.1% | 20.4% | 16.9% |
| Raw-bit context, three-seed mean | 51.0% | 7.9% | 93.1% |
| Decoded own history, three-seed mean | 51.5% | 10.3% | 77.6% |
| Decoded cross-message context, three-seed mean | 51.6% | 9.3% | 82.7% |

![Completed comparison](figures/completed-detector-comparison.png)

Macro recall is the unweighted average over six original attack families. F1 uses the 19-capture cohort of original attacks plus all three clean captures; negative background windows within attack captures are included. Alarm occupancy combines exposure across all three clean captures and is not the fraction of windows flagged. The saved results additionally retain the full 32-capture evaluation, derived attacks, per-family outcomes, clean episodes, coverage and seed variation. Figure whiskers show seed min–max, not confidence intervals. All candidates failed the intended detector-improvement gate.

Saved evidence: [complete experiment 001 results](../research/evidence/experiment001-results.json), [independent evidence acceptance and limits](../research/evidence/ACTUAL_EVIDENCE_ACCEPTANCE_001.json), and [figure source hash and numerical values](../research/evidence/comparison-figure-source.json).

## What the failure analysis changed

Fixed-case analysis found large prediction errors on stable legitimate signal values, including predictions outside native codec bounds. Separately, averaging heterogeneous field residuals can dilute a binary signal discrepancy. These are reasons to change the objective and scoring, rather than assume that a larger network or additional context will solve the problem. Sparse diagnostic examples are not prevalence estimates or proof of physical causality. The [mechanism decision](../research/evidence/CLEAN_MECHANISM_DECISION_001.json) preserves those limits.

## Follow-up experiment 002

The fixed [experiment brief](../research/evidence/EXPERIMENT_BRIEF_002_EFFECTIVE.json) specifies:

- A mandatory decoder-free channel predicting physical payload-bit XOR changes.
- An optional target-excluded conditional-versus-marginal consistency channel using accompanying bits and fresh other-ID history.
- Fitting-only per-task median/MAD normalization, benign-only calibration, and explicit unknown/unsupported handling.
- Paired metadata and change-only controls, three seeds, and unchanged whole-capture allocation and evaluation populations.

All six formal models completed 20 epochs. All three full fitting-reference passes and their independent saved-artifact audits completed. Three of five calibration chunks completed; the first chunk of the second calibration capture was interrupted at source row 458,752 of 524,288 on explicit user stop. The partial attempt is preserved and unaccepted. Calibration finalization, feasibility review and attack evaluation remain pending. There are **no experiment 002 accuracy results or verified gains**.

## Scope and reproducibility limits

ROAD has already been exposed during development. Its provider decoder was developed using recordings overlapping evaluation, so decoder-assisted results are diagnostic and cannot alone validate a qualified deployment pipeline. No vehicle-hardware, operational-security or vehicle-safety claim follows; the practical false-alert budget is undecided.

The [research source snapshot](../research/autonomous_detector/) preserves the actual development scripts, tests, evaluators, guards and execution repairs. It is an archival research snapshot, not an installed `cavlab` feature or a portable one-command reproduction. Several scripts contain local workspace paths and require the original manifests, public data, fitting caches and model artifacts, which are not included. Historical hashes bind the original local artifacts; moving the files does not recreate those artifacts. No model weights, raw/processed recordings, third-party papers, account settings or active automation state are published.

The next authorized continuation would reconcile the preserved stopped queue/lease, finish calibration under the accepted execution protocol, independently audit feasibility and then either test the fixed candidate or make a prospectively documented mechanism change. Do not silently reuse partial outputs or tune cutoffs against test labels.

## Publication checks

The repository test suite ran 449 tests before publication: 448 passed and one errored because the CAN Python environment does not have the optional CARLA SDK (`test_collision_session` imports `carla_gui`, which imports `carla`). This is not a fully passing suite or a live simulator check. The research snapshot retains its separate historical fixture/audit evidence; copying it into Git does not rerun numerical experiments.
