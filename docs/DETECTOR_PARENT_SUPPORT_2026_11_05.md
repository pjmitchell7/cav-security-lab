# Full-fitting support census: November 5, 2026

The fixed-mixture clean test exposed a large coverage problem. This census asks whether the original sampling discarded parent states that were available in the full fitting recordings. It does not train another detector.

The check used all 11,434,857 rows from the original seven training captures. It also reconstructed the actual r2 selection: 1,066,579 known-ID rows and the 16,384-row global fallback, using the original vocabulary/capture order and row manifest. Every one of the 107 model states matched the selected parent denominators and all 256-code byte marginals. This selection is separate from the smaller 174,602-row implementation-parity sample.

Full-fitting counters were sealed before reading the two calibration and three clean captures. Those five captures were lookup queries only. All 12,714,662 query rows and 397,303 valid windows were retained, and the original unresolved reasons and geometry were reproduced before calculating descriptive support floors.

| Benign capture | Valid windows | Original unresolved windows | Still unresolved with full fitting support |
|---|---:|---:|---:|
|ambient_dyno_drive_basic_short|33,237|26,588|25,775|
|ambient_dyno_drive_radio_infotainment|29,150|8,550|7,603|
|ambient_dyno_drive_benign_anomaly|24,104|19,282|18,884|
|ambient_highway_street_driving_diagnostics|35,147|35,147|35,147|
|ambient_highway_street_driving_long|275,665|275,665|275,665|

Only 398 clean windows recover, leaving 329,696 unresolved. Both on-road captures remain entirely unresolved. The problem also remains substantial in the two DYNO calibration captures, so a DYNO-versus-road explanation alone is insufficient.

Even perfect recall and zero other false positives would leave F1 ceilings of 12.93% for original19 and 22.38% for full32 under this support rule. These are bounds, not measured attack F1. Retraining the same tree on every existing fitting row cannot remove this coverage bottleneck. The failed M scoring objective is not inherited by default either.

The producer took 404.14 elapsed seconds and 369.23 CPU seconds, with a 73,764,864-byte peak working set. A separate scalar implementation took 267.03 elapsed seconds and 266.13 CPU seconds. It independently recounted every one of the 1,533,952 parent-count cells and 5,992 active-marginal cells, then replayed the five benign streams and checked the exact window floors. It did not independently rebuild the original selected-row/global identity lists. A checker typed-array conversion error was caught in an invented fixture and corrected before the real audit; the producer data and results were unchanged.

The next question concerns representation: are these genuinely unseen wire-bit states, unseen pairs, or familiar bits appearing in new byte combinations? The saved count tables permit that distinction without another training pass. Any weaker support view will be reported as a descriptive counterfactual. It will not relabel traffic healthy, select a model, or prove detection capability. A conclusion about all retained parent bits also cannot rule out every possible feature selection or knowledge-based defense.

[Source and invented-data checks](../research/autonomous_detector/exp015/README.md) and [compact evidence](../research/evidence/parent-support-20261105/summary.json) preserve the result. All prior artifacts remain available. The overall detector target is still unmet.
