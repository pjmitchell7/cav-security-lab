# Detector engineering journey

This index preserves the experiment trail. A completed experiment is not necessarily a successful detector. Original artifacts, frozen protocols, failed attempts, independent reviews, and archive manifests remain authoritative.

Development and research review used Codex/AI assistance. Here, an independent review means a separate agent checked a specified artifact or saved result; it does not mean an independent laboratory reproduced the study. Numerical receipts and their stated scope are the evidence for executed checks.

| Branch | What it tested | Outcome and lesson | Evidence |
|---|---|---|---|
| Proposal comparisons | Message identity, timing, and temporal context in benign-only CAN detection | Historical comparison remains separate from subsequent detector engineering. | Original proposal and saved comparison artifacts |
| 003–006 | Conditional scoring, score combination, and own-history/joint payload approaches | These mechanisms were already explored; new proposals must explain their difference rather than rename them. | experiments/ and experiment ledger |
| 007 | Protected absolute-state linear prediction | Benign generalization failed; retained as a closed branch. | piccolo-engineering/ and experiment ledger |
| 008 | Protected byte trajectory support | Support/tail checks did not establish useful proper-loss improvement. | experiments/008-protected-byte-trajectory-support-feasibility/ |
| 009 | Decoder-free external-context snapshot prediction | Six-family macro recall 83.77%, original19 F1 11.49%, full32 F1 19.19%; clean-window false-positive rate 91.42%. High recall was dominated by widespread warnings. Candidate failed. | piccolo-engineering/EXP009_FULL32_INDEPENDENT_ACTUAL_ACCEPTANCE_V1.json |
| 009 support attribution | Whether sampling missed normal states already available in the original fitting recordings | Full-fit counting could recover only 6.92% of the observed deficient clean bit opportunities. This is not recovered frames, windows, or F1. Sampling alone was rejected as the main repair. | piccolo-engineering/EXP009_FULLFIT_COUNT_INDEPENDENT_ACTUAL_ACCEPTANCE_V1.json |
| 010 discovery draft | Fit-only inferred signal boundaries | Withdrawn before execution: constant-bit boundaries preserve the suspected failure rather than fix it. | piccolo-generalization-20261103/EXPERIMENT_BRIEF_010_WITHDRAWAL_V1.json |
| 010 current | Fixed byte/word code coordinates with supported native-value density versus a matched bit model | Under construction. Invented component checks passed; real-recording input qualification precedes fitting and evaluation. No detection improvement demonstrated yet. | piccolo-generalization-20261103/EXPERIMENT_BRIEF_010_V3.json |

## Current decision

The next experiment asks whether a carefully supported byte/word representation can recognize legitimate combinations of bits without sounding constant alarms, while retaining attack sensitivity. These are fixed wire coordinates, not decoded physical signals. Partition selection uses fitting recordings only. Complete benign held-out recordings can reject the method before attack evaluation. All unsupported conditions remain visible as uncertainty.

This branch is a candidate for the final research-project analysis, not a promised final model. A negative result must remain reportable. The original proposal's comparison and the engineering extension must be distinguished.

## Preservation and recovery

Keep protocols, source revisions, hashes, capture roles, checkpoints, numerical results, unsuccessful attempts, and decision reasons. Large inactive payloads may move to verified cloud archives; compact manifests and recovery pointers must stay local. A table or graph alone is not a replacement for reproducible evidence. No local source is removable until its complete backup and recovery check pass, and active dependencies are excluded.

Existing archives: storage-archive-20261025/, storage-archive-20261029/, storage-archive-20261103/. Current archive inventory is being reassessed; no new removal is implied by this index.
