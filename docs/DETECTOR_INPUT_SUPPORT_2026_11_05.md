# Input support at bit, pair and byte resolution

The full-fitting census left 329,696 clean windows unresolved. This follow-up checks whether those missing parent-byte values are merely new combinations of familiar bits, or include individual bit states absent from the original fitting data.

No model was retrained. The calculation projects the sealed seven-capture fitting counts onto all eight parent bits and all 28 bit pairs. It then replays all five benign captures with the original 64-frame windows, hop of 32, source order and gap rule. Unknown identifiers and missing active marginal data remain separate causes. A new combination is never automatically classified as healthy.

| Capture | Valid windows | Missing individual bit state | Missing bit or pair state | Missing whole-byte value |
|---|---:|---:|---:|---:|
| Dyno basic short, calibration | 33,237 | 0 | 13,595 | 25,775 |
| Dyno radio, calibration | 29,150 | 0 | 1,179 | 7,603 |
| Dyno benign anomaly, clean test | 24,104 | 2,426 | 16,359 | 18,884 |
| Driving diagnostics, clean test | 35,147 | 11,034 | 34,963 | 35,147 |
| Long driving, clean test | 275,665 | 218,961 | 254,922 | 275,665 |
| **All three clean tests** | **334,916** | **232,421** | **306,244** | **329,696** |

The columns are nested window-level counts, including fixed non-parent causes. A window can contain several causes; field counts were not added together to estimate recovery. Fixed unknown-ID and marginal-absence causes are zero in this particular lookup population.

The missing elementary states are substantial, particularly in long driving. Accepting every new combination of familiar bits would still leave 232,421 clean windows unresolved under a rule requiring empirical support for every retained parent bit. At perfect attack recall and with no other false positives, that rule's F1 ceiling is 17.41% on original19 and 29.03% on full32. These are necessary bounds for this particular support policy, not measured attack scores or a theorem about all possible detectors.

Both calibration captures have zero elementary-state deficits. Passing calibration alone would therefore hide an important failure on the complete clean driving recordings. The earlier whole-byte problem also appears in calibration, so the explanation depends on representation rather than simply calling every difference a change of driving domain.

This closes a simple bit-factorized support rescue that still requires all of the same parent inputs. A different, explicitly defined input selection or a supported physical representation remains a separate hypothesis. Dropping a constant input does not teach unseen child outputs or repair the previously observed coolant-score collision. No new architecture, cutoff or detector improvement is claimed here.

The producer took 380.31 elapsed seconds and 378.53 CPU seconds, peaking at 76,591,104 bytes of working memory. An independent standard-library implementation took 151.16 elapsed seconds and 149.66 CPU seconds, with a 44,957,696-byte peak. It reproduced every projected count, class assignment, route exposure, earliest witness, source/window hash and saved floor across all 12,714,662 benign query rows and 397,303 valid windows. The original fitting raw recordings were not scanned again; their sealed counts inherit the prior independently accepted full census.

[Scientific kernel and invented-data fixture](../research/autonomous_detector/exp016/README.md) and [compact evidence](../research/evidence/input-support-20261105/summary.json) preserve the result. Original models and prior experiments remain intact. The overall detector target remains unmet.
