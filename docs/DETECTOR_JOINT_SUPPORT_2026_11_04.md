# Joint-support diagnostic: November 4, 2026

The completed field-level test recovered the original reverse-light targets but missed all 43 coolant opportunities and failed three clean-component checks. This diagnostic investigates that failure without retraining or changing cutoffs.

## Observed byte relationship

For CAN ID 1255, byte 5, the two upper bits vary individually in fitting data but never take equal values in the examined benign populations. The attack value255 sets both bits. All 256 byte values and all 28 bit pairs were counted; the table below highlights the implicated pair after the complete reduction.

| Population | Observed opportunities | Pair00 | Pair01 | Pair10 | Pair11 | Byte255 |
|---|---:|---:|---:|---:|---:|---:|
| Selected fitting rows, seven captures |1,792|0|872|920|0|0|
| Complete calibration, two captures |8,346|0|6,440|1,906|0|0|
| Complete clean holdouts, three captures |44,367|0|44,367|0|0|0|

The selected fitting marginals reconcile exactly to the prior model's eight per-bit counts, including each capture. Every clean byte value was present in selected fitting data. However, 12,737 of 36,906 opportunities in the long clean capture used values absent from calibration. Marginal code support therefore differs from conditional-context support and calibration coverage.

Pooled bit dependence supports a joint-output hypothesis when context is ambiguous. It does not prove that every conditional predictor loses this information. Absence from these recorded populations is not a physical law or a future false-alert guarantee.

## Why the previous byte model still matters

An earlier categorical-byte dependency tree already retained whole-byte states and nevertheless missed coolant and both reverse families. Its source uses uniform 256-value probabilities when an active parent value was unseen, while an inactive parent falls back to marginal counts. The next bounded check will distinguish probability/support effects from dilution when field scores are averaged and compared with the global cutoff. No new detector has been selected from these counts.

The temporal control also needs its full context: sustained original coolant/reverse crossings were 100%, but sustained crossings on derived masquerades were 0/33,0/5,174 and0/7,731. Original fabrication success cannot stand in for complete-population detection.

## Reproducibility and scope

The [numeric summary](../research/evidence/joint-support-20261104/summary.json) records source evidence hashes, measured costs and limitations. The [22-case table](../research/evidence/joint-support-20261104/weak-cases.tsv) retains earliest predeclared source coordinates, including clean cases, with saved decisions and available scores. It is an explanatory sample, not a replacement evaluation population. All 32 capture censuses were retained.

The [streaming reduction code](../research/diagnostics/joint_byte_contingency.py) and [invented-data checks](../research/diagnostics/check_joint_byte_contingency.py) cover byte histograms, pair and marginal conservation, strict array parsing and malformed-input rejection. The code is a diagnostic, not a production detector. The count job took 8.703 elapsed seconds, 8.344 CPU seconds and approximately 43.6 MB peak working set, producing 153,246 bytes of artifacts.

Independent saved-result checks recomputed histograms, pairs, marginal reconciliations and selected-coordinate arithmetic. They did not independently replay original binary membership, physical decoding or model predictions. All prior models and results remain preserved. The simultaneous whole-detector recall/F1 targets remain unmet, and exposed ROAD remains development evidence.
