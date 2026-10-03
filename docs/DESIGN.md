# CAN research design

The main workflow is capture preparation, benign-only fitting, calibration, held-out evaluation, and interpretation. The desktop workspace is an entry point to that workflow. CARLA is a companion for simulated physical outcomes; its guidance policy is a different system from the CAN detector.

## What the comparison can establish

The dense reference flattens a 64-frame window. Four GRU configurations preserve its sequence and add message identity and timing according to the proposal. The backbone and training settings are fixed within the GRU family, and every run records its parameter count.

The ID configurations change both representation and objective: categorical IDs replace the continuous numeric-ID reconstruction target, and a categorical prediction loss is added with weight 0.2. Their results describe the specified configuration, not the isolated causal effect of an embedding. Timing adds two continuous reconstruction targets, changing the dimensions averaged in MSE. Each model receives its own frozen benign calibration threshold; raw score magnitudes are not compared between configurations.

Repeated seeds measure training variation on one split. They do not supply independent drives or a confidence interval over vehicles. The completed sequence, ID-only, and timing findings are summarized in [sequence results](SEQUENCE_FIRST_RUN.md), [ID results](ID_RESULTS.md), and [timing results](TIMING_RESULTS.md). The [combined-feature results](COMBINED_RESULTS.md) and [five-model summary](MODEL_COMPARISON_RESULTS.md) complete the fixed comparison. The separate ROAD preparation will test replication within another dataset, with its own training and calibration.

## Evidence before convenience

Each run reserves a new output directory before fitting. Configuration, source/data hashes, epoch progress, calibration scores and completion state remain with the model and test outputs. An interrupted run is retained as partial evidence. Summaries reject mixed configurations and explicitly label historical runs that lack complete provenance.

Saved-score diagnostics establish window alignment before attaching frame-level properties. New run diagnostics must also match the training-time prepared-file hashes. A score histogram can explain where errors overlap; it cannot establish why a learned model produced them without further controlled analysis.

I report the count and duration behind false-alert rates, detected and missed episodes together, and per-family recall before interpreting aggregate precision. A high precision result with nearly zero recall on an attack family is a detector limitation.

## Remaining comparisons

As of September 23, 2026, all fifteen principal Car Hacking fits are complete: three seeds each for the dense reference and four GRU configurations. The feature-comparison launcher completed successfully with an unchanged source snapshot. Next, verify ROAD attack metadata and labels before preparing a separate fit/calibration/test split. Add independent benign drives where possible. A training-vocabulary novelty rule and a simple per-ID timing reference remain useful supplementary controls, especially because most DoS/Fuzzy injected identifiers are absent from the current training vocabulary. Declare those controls separately; they do not replace the five-model comparison or justify tuning against held-out attack labels.

See [CAN protocol](CAN_PROTOCOL.md), [data format](DATA_FORMAT.md), and [saved-score diagnostics](CAN_DIAGNOSTICS.md) for the executable workflow and measurement limits.


## Continuation note, 2026-10-03

This document records its original dated decision or implementation state. The [assistant handoff](ASSISTANT_HANDOFF.md) reconciles the current status: supervised timing integration and the additive attack-bearing engineering check are complete; independent recording qualification remains open. The owner manages advisor correspondence. The omitted email draft is personal correspondence, not a published protocol.
