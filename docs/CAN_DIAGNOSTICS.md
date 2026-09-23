# Understanding saved CAN results

I analyze saved scores to locate weaknesses without changing the fitted model or its calibrated threshold. This document retains the first ten-epoch development findings and the subsequent thirty-epoch baseline analysis. Neither result is ready to serve as an intrusion detector across all attack families.

## Reproduce the analysis

From the repository in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m cavlab.can_diagnostics --run runs/can/baseline-20260922/car_hacking/dense/seed-42 --data data/processed/car_hacking --out runs/analysis/dense30-seed42-review
```

Choose a new output directory for each analysis. The command leaves the saved model, prepared data, split, and threshold unchanged. It writes `diagnostics.md` and `diagnostics.json`. No training or model inference is performed; only the existing score archive and prepared frame files are read.

The thirty-epoch seed-42 analysis is under `runs/analysis/dense30-seed42-verified-20260922/`. The earlier ten-epoch development analysis remains unchanged under `runs/analysis/dense10-20260922-final/`. Run artifacts remain outside Git; this document retains the findings and method.

### Prepared-input identity

For schema-2 runs, the diagnostic requires `config.dataset_artifacts_sha256` to contain exactly the prepared metadata, vocabulary, scaler, and every segment array. It compares each recorded digest with the current file before attaching feature distributions to the saved scores, reconciles the separate metadata digest, and rejects missing, unexpected, invalid, or mismatched hashes. The same files are hashed again after analysis to reject changes during processing.

The JSON's `input_identity.status` is `verified_against_training_hashes` only when those comparisons pass; the Markdown report shows the result prominently. This closes a gap in the first diagnostic version: matching labels and timestamps alone could have accepted modified payloads or timing. Hash verification establishes which inputs were used; it does not establish model quality.

Legacy runs without training-time hashes are explicitly marked `legacy_training_hashes_unavailable`. Current hashes are recorded and stability is checked, but historical byte identity is unverified. Those outputs remain descriptive analyses with limited provenance. To reproduce the ten-epoch analysis, use `--run runs/dev/can10/car_hacking/dense/seed-42` and a new output directory.

## Thirty-epoch baseline, seed 42

All ten prepared-data artifacts match the schema-2 hashes recorded at training startup and remained unchanged during this analysis. All 412,586 scored windows also passed the capture, family, label, and timestamp alignment checks.

| Capture family | Labeled attack windows | Detected windows | Window recall |
| --- | ---: | ---: | ---: |
| DoS | 34,264 | 9 | 0.0263% |
| Fuzzy | 40,641 | 40,255 | 99.0502% |
| Gear | 59,496 | 37 | 0.0622% |
| RPM | 64,997 | 38,198 | 58.7689% |

The unchanged saved threshold is approximately 0.994468. The normal holdout has 27 flagged windows out of 6,179, a 0.4370% false-positive rate. DoS and Gear remain largely undetected despite the additional training. These single-seed diagnostics describe the thirty-epoch baseline; repeated-seed comparison and independent validation are separate steps.

## Historical ten-epoch development result

The saved decision rule is `score > 1.014776587486267`, selected from the original benign calibration split. All 412,586 saved score rows matched their prepared capture, attack family, label, and exact start/end timestamps before frame-level information was attached.

| Capture family | Labeled attack windows | Detected windows | Window recall | Attack score median | Attack score p99 |
| --- | ---: | ---: | ---: | ---: | ---: |
| DoS | 34,264 | 1 | 0.0029% | 0.809482 | 0.924311 |
| Fuzzy | 40,641 | 40,203 | 98.9223% | 1.33827 | 1.60636 |
| Gear | 59,496 | 5 | 0.0084% | 0.822864 | 0.941425 |
| RPM | 64,997 | 26,636 | 40.9804% | 1.00184 | 1.11646 |

The normal holdout has 23 flagged windows out of 6,179, a 0.3722% false-positive rate. These are overlapping windows, not independent trials, frame detection rates, or attack-episode probabilities.

### Sparse attacks do not explain the main DoS/Gear failure

- **DoS:** 27,849 windows contain more than 50% and up to 75% labeled attack frames. None cross the threshold.
- **Gear:** 56,660 windows contain more than 25% and up to 50% labeled attack frames. Only four cross the threshold.
- **Fuzzy:** At 25–50% labeled attack frames, 38,144 of 38,150 windows cross the threshold. At no more than 10% labeled attack frames, only 17 of 288 do.

Window dilution affects Fuzzy near attack boundaries, but does not account for the dense model missing attack-heavy DoS windows. The DoS and Gear score distributions substantially overlap scores from windows without labeled attacks in the same capture.

### The available features suggest the next comparison

| Frame population | ID membership | Payload observation | Sampled median per-ID interval |
| --- | --- | --- | ---: |
| Normal training | All IDs in the training vocabulary | 40.0599% of valid payload bytes are zero | 10.016 ms |
| DoS labeled attack | All 587,521 frames use OOV ID `0x000` | All valid payload bytes are zero | 0.497 ms |
| Gear labeled attack | All 597,252 frames use known ID `0x43F` | 37.5% of valid payload bytes are zero | 1.142 ms |
| RPM labeled attack | All 654,897 frames use known ID `0x316` | 12.5% of valid payload bytes are zero | 1.150 ms |
| Fuzzy labeled attack | 98.6417% of frames use OOV IDs | 0.3906% of valid payload bytes are zero | 6,033.702 ms |

OOV means outside the 27-ID vocabulary learned from the benign training segment. The dense model maps all unknown IDs to one numeric zero code; an unknown ID does not trigger an alert by itself. Its reconstruction score uses payload, DLC, and numeric ID code, without bus or per-ID timing.

The timing figures use 20,000 evenly spaced frame ranks per label and segment. The populations use different ID mixtures, so these aggregate medians do not establish a within-ID causal difference. Timing resets at segment boundaries, and first-seen IDs get a zero interval. Fuzzy's large per-ID gaps also reflect many distinct injected IDs. Counts, ID rates, and payload statistics use all frames and are exact.

These observations support the already planned ID-aware and timing-aware comparisons. They do **not** establish which feature causes the saved model's reconstruction error or guarantee that another model will detect the attacks. I will keep the held-out labels out of threshold selection and model tuning.

## Method and evidence

The diagnostic:

1. Checks the saved manifest identity against the prepared metadata and validates the 64-frame, 32-hop contract. Schema-2 runs must additionally match every training-time prepared artifact hash before feature analysis; legacy runs carry an explicit limitation.
2. Reconstructs every test window in capture order. It requires an exact match on capture, family, binary window label, and start/end timestamps before calculating the labeled-frame fraction.
3. Checks saved alert flags and per-family confusion counts against the unchanged saved threshold.
4. Calculates exact score quantiles, recall, and false positives by family, label, and attack density. These are descriptive summaries, not threshold searches.
5. Reads prepared captures in chunks of 100,000 frames. It calculates exact ID histograms, OOV counts, DLC counts, valid payload byte histograms, per-position byte means, timing means, and timing maxima. Padding outside DLC is excluded from payload statistics.
6. Samples up to 20,000 evenly spaced ranks within each frame label and segment for timing quantiles. The JSON labels those quantiles as sampled; no confidence intervals or random-sampling guarantees are implied.
7. Rechecks prepared artifact hashes after analysis and rejects changes. Records SHA-256 hashes for the score archive, saved run artifacts, metadata, vocabulary, scaler, prepared segments, and diagnostic implementation, along with the analysis Python/NumPy versions and explicit input-identity status.

Frame processing is chunked; score arrays and distinct-ID counters remain in memory. The JSON includes complete ID and payload histograms. The Markdown report is a readable summary.

Legacy run files do not record prepared-file hashes at training time. For these runs, analysis hashes identify only the artifacts read now; matching labels and timestamps cannot prove that every payload byte, timing value, vocabulary entry, or scaling value is unchanged since original training. Schema-2 analyses explicitly compare those prepared-file hashes with their recorded training identities. Raw-capture hashes are retained from preparation metadata and are not recomputed by this command.

## Next research step

Run the predeclared five-variant comparison with repeated seeds and frozen benign-only calibration. Keep timing/capture caveats visible, report per-family outcomes and false alerts, and reserve an independently prepared dataset for subsequent confirmation. A lower test-informed threshold would conceal the current failure instead of explaining it.

This work is offline CAN intrusion detection. CARLA remains a separate physical-outcome sandbox until a defined CAN-to-simulator interface exists.
