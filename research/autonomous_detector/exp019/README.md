# Frozen coolant-target byte expert

This is an offline expert for raw CAN ID **1255**, physical byte **5** (bits 40–47), in the anonymized ROAD vehicle mapping. It assesses that byte only when DLC is at least 6. It uses no DBC, physical-unit decoder, contextual predictor, CAN transmission, service, or training loop.

The categorical prior and its matched factorized control use the same 1,792 complete-byte observations from the original seven selected benign fitting captures. For count `n[y]` and total `N`, the categorical probability is `(n[y] + 1/256) / (N + 1)`: total Dirichlet strength one. Each exact bit marginal is `(ones + 1/2) / (N + 1)`. The control is the product of those eight marginals, so both scores are **whole-byte** negative log probabilities; the control is not a maximum-bit score.

`frozen_model.json` contains the fitting histogram, original bit counts, provenance commitments, and all 256 scores per arm as exact binary64 hexadecimal strings. Both points were calibrated independently on the same two complete benign captures, with 8,346 resolved matching observations. The higher empirical 99th-percentile rule and strict `score > cut` comparison are frozen. Runtime uses saved lookups, avoiding platform-dependent logarithm recomputation or refitting.

The selected-identity commitment is SHA-256 of UTF-8 `json.dumps(ordered_selected_identities, sort_keys=True, separators=(',', ':')) + '\n'`, with one terminal LF, preserving the original fitting-capture order and within-capture selected-row order; each row is `[capture_ordinal, original_source_row, native_byte5, DLC]`.

## Use

From the repository root:

```python
from research.autonomous_detector.exp019.detector import score_frame

result = score_frame(1255, bytes.fromhex("00000000008D0000"), dlc=8,
                     include_factorized=True)
print(result["status"], result["decision"])
```

`score_frame(can_id, payload, dlc=None, *, include_factorized=False)` accepts bytes, bytearray, or a one-dimensional byte memoryview. IDs may be standard or extended classic-CAN identifiers; payload length and DLC must be in 0–8. Omitted DLC means the buffer length. An explicit DLC of 5 stays `UNRESOLVED` even if a padded eight-byte buffer contains byte 5. A buffer shorter than its declared DLC is also `UNRESOLVED`. Other valid IDs return `NOT_ASSESSED`. Invalid types or out-of-range values raise an exception.

For an assessed frame, `decision` is `ALARM` or `NO_ALARM`; the optional `factorized` entry reports the matched control at its own frozen point. `empirical_unseen` means the code was absent from the fitting histogram, not that it is physically impossible. **`NO_ALARM` is not a healthy-vehicle conclusion.**

## Observed development result

An independently replayed comparison covered 17 complete ROAD captures: seven original focal attacks, seven derived companions, and three clean captures. In the **one original coolant attack capture**, the categorical expert crossed its point on all 43 positive target observations, including all 33 sustained observations. The matched factorized control crossed on none. The derived coolant capture showed the same target counts, but shares lineage and is not an independent replication.

The categorical expert had zero matching alerts on the three clean captures (44,367 matching observations); the factorized control had 99. These are observations on development-exposed recordings, not a guarantee of zero future false positives. The field and mechanism were chosen after earlier failures. This checkpoint is not independent unseen validation, an industry-grade detector, a whole-IDS classifier, or satisfaction of the original19/full32/six-family research goal. Alerts in unrelated subsystems cannot count as coolant recovery. AP is not assessed by this point-based result.

## Checks

```powershell
python research/autonomous_detector/exp019/fixture_detector.py
python research/autonomous_detector/exp019/fixture_matched_byte_prior_019.py
```

The portable fixture checks every code and both tables bit-for-bit, cutoff ties, strict comparisons, missing/truncated payloads, ID/type bounds, and checkpoint count/shape consistency. Optional `--accepted-directory`, `--native`, and `--acceptance` arguments verify saved-JSON per-code count parity against the accepted inventory; they read no raw recordings and run no new performance experiment. The probability fixture separately checks exact rational mass and marginal identities. Source-row membership requires recorded provenance; matching counts alone cannot prove it.
