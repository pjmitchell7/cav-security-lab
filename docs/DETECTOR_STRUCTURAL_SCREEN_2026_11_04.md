# Native-coordinate support policy: early rejection

A complete necessary-condition screen rejected the current byte/word support policy before model fitting. The screen covered all 6,228,935 frames from four fitting captures, all three representations and all four disjoint inner-heldout rotations. Every one of the twelve bit-coverage and fully-covered-frame bounds failed the predeclared 95% requirement. Even optimistic fully covered frame bounds ranged from 46.20% to 84.78%.

| Representation | Lowest optimistic bit coverage across captures | Lowest optimistic fully covered frame coverage | Required in every capture |
|---|---:|---:|---:|
| BYTE |86.91%|46.20%|95%|
| WORD_LE |83.39%|54.57%|95%|
| WORD_BE |79.86%|54.26%|95%|

The bound checks only output ranges observed in at least two fitting captures and minimum selected-query counts. It deliberately ignores additional failures of conditional context, leaves and predictor competence. Therefore failure rules out this exact policy; passing would only establish a prerequisite. Training cannot repair a failure of this optimistic bound while keeping the policy fixed. This result does not rule out every numerical representation or benign-trained detector.

The run finished normally in 236.58 seconds, with 215.64 CPU seconds and 390.0 MB peak working set. Independent saved-result review checked source and artifact identities, runtime closure, full denominators and exact integer threshold arithmetic; it did not independently replay raw interval membership. No detection recall, precision or F1 was measured for this candidate. The overall detector-improvement target remains unmet.

[Complete twelve-report summary and source hashes](../research/evidence/checkpoints/2026-11-04-structural-screen/RESULT_SUMMARY.json). Operational wrapper snapshots require the preserved authenticated local input/runtime archives; this checkpoint is not a standalone fresh-clone reproduction. Private machine inventories, execution grants, working discussions, raw data and weights are excluded.
