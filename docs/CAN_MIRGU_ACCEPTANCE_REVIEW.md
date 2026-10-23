# CAN-MIRGU implementation acceptance and reporting review

Verification date: 2026-09-30. Scope: synthetic implementation checks and an audit of existing saved outputs. No new real-capture scoring, model training, threshold selection, CARLA execution, or hardware experiment was performed in this pass.

## Historical evidence stays exploratory

The completed run at `runs/can/can-mirgu-timing-v1-20260930-fixed1` is preserved byte for byte. Its required synthetic acceptance gate was not run before scoring. Checks performed afterward cannot repair that historical protocol omission. Its detached launcher also did not retain an integer operating-system exit code.

The source HEAD was `6431985eb43f03727ae0ca7bfe8df2c85b8c4693`, with substantial pre-existing uncommitted work. Before changing the evaluator, its original implementation/config/protocol bytes were matched to the completed run and copied to [the frozen source record](../runs/reports/can-mirgu-frozen-evaluator-v1-20260930/snapshot.json). This is a source record, not a standalone execution environment. The frozen protocol and JSON contract remain unchanged. No commit or push was made in this pass.

## Saved-output corrections

The [separate correction report](../runs/reports/can-mirgu-reporting-correction-20260930/summary.md) verifies all 105 original checksum entries twice, including prepared caches as opaque files. It opens the 45 saved evaluation score archives and hash-pinned annotation metadata, without reading raw CAN captures or loading prepared frame arrays. The correction report has its own checksums and audit-code hashes.

| Check | Supported result |
| --- | --- |
| Headline confusion metrics | All 270 capture rows, 24 population rows, and 24 clean-day rows matched. Recall, ordinary FPR, precision, scores, labels, and cutoffs are unchanged. |
| Condition-specific coverage | Whole-bus density had incorrectly inherited per-ID eligibility. Correcting its supported finite-window subset changes 135 evaluation coverage-count rows and 121 conditional FPR rows. The largest conditional FPR change is 0.0216731 percentage points. This does not change ordinary FPR. |
| Calibration coverage | Whole-bus full-coverage count changes from 306,463 to 306,481 at each cutoff. Historical calibration full-subset FPR cannot be reconstructed from the saved aggregates. |
| Constant-control precision | The always-positive control on entirely benign calibration traffic has precision 0, because TP=0 and FP=306,481. The original null value was incorrect. |
| Interval context | Full time-support overlap and sampled-row membership disagree on zero windows across the 36 attack captures. Synthetic checks nevertheless cover intervals between sampled arrivals. |
| Always-positive clean burden | It occupies 100% of supported time while producing only 16 merged episodes, or 1.3838/hour over 41,624.665313 observed seconds. Low episode count alone is therefore not a useful success criterion. |

The original event tables were schema-checked in this correction pass, not independently reconstructed. The earlier study's event results retain their original exploratory limits.

At q99 in the masquerade captures, the saved per-ID frame counters contain one threshold-crossing positive-labeled frame and 210 crossing background frames, alongside 200 positive windows classified as hits. Those capture totals do not identify the frame responsible for an individual positive window. At q99.5 the corresponding frame counts are one and 80; at q99.9, one and zero. Overlapping windows and unrelated background arrivals prevent a causal conclusion from these counts.

Two historical omissions remain explicit: calibration window scores/time supports were not archived, and evaluation frame-score evidence was not saved for window-level attribution. No missing values were filled by rescoring this exposed dataset.

## Safeguards for future evaluations

The evaluator now runs the synthetic acceptance suite before source-data verification. Failed or skipped checks block the run. The acceptance receipt binds source hashes to the tested implementation; exact parsed config bytes, code, raw/prepared inputs, profiles, thresholds, and receipt files are checked for changes. A future run also saves a source snapshot.

Recovery preserves the original start time and lock hashes, verifies saved frozen artifacts before proceeding, retains previous acceptance receipts, and records the next receipt separately. Existing score archives must match recomputed arrays; differing or damaged artifacts are preserved and rejected. Completion summaries are written only after final integrity checks succeed.

Future reporting separately records per-ID and whole-bus finite/full support, incomplete tails, source-gap support, timestamp ties, unsupported/unfamiliar identifiers, fixed threshold ties/saturation, constant-control burden, real/masquerade pairs, and elapsed versus process-CPU runtime. Calibration scores/supports are retained. Per-ID crossing evidence includes positive/background window masks, original row boundaries, availability, and decisions. Suspension exports no label-based injection attribution, because its labels describe absence intervals. Whole-bus density has no per-frame trigger attribution.

These checks cover invented importer boundaries, original-row labels, hexadecimal IDs, timestamp ties/backsteps, gaps and reset boundaries, duplicate interval occurrences, cutoff equality, unscorable positives, event delivery timing, exposure/occupancy, control behavior, label isolation, artifact preservation, and the evaluator's output wiring. They test implementation behavior; they do not validate the truth of public labels, physical clocks, independent sessions, or security effectiveness.

Run only the synthetic gate and save a fresh receipt:

```powershell
.\.venv-road-gpu\Scripts\python.exe -B -m scripts.check_can_mirgu_acceptance --out runs\reports\can-mirgu-acceptance-20260930\acceptance.json
```

The [receipt](../runs/reports/can-mirgu-acceptance-20260930/acceptance.json) records the exact test count, case names, versions, outcome, and source hashes. The saved-output audit has a separate synthetic fixture module, `tests/test_can_mirgu_reporting_audit.py`.

All 59 acceptance checks passed with no skips or errors on Python 3.12.6 / NumPy 2.5.3. The reporting-audit module's 11 fixtures also passed, for 70 focused checks across the two scopes. Four acceptance cases exercise complete invented runs, including saturated calibration, interrupted recovery, and cutoff metadata tampering. Temporary captures are invented fixtures; the external source contract, annotation boundary, Git metadata, and nested acceptance call are mocked in those integration cases.

The revised evaluator cannot resume historical runs under changed code. Any future real-data evaluation requires a new output directory and remains exploratory on these already inspected files. A successful fixture gate does not make a reused public holdout fresh.

## Next useful work

For engineering reliability, design and implement supervised passive replay: isolate a scorer that can stall, bound ingress and event queues, track delay/drop/coverage explicitly, and demonstrate fault/recovery behavior with controlled fixtures. Keep processing health separate from detector effectiveness and keep alerts separate from actuator control.

For detection effectiveness, obtain documented independent acquisition sessions with comparable clean/attack operating conditions before adding model complexity or declaring another confirmation result. The current timing signal does not resolve weak masquerade performance, environmental confounding, or cross-vehicle transfer. Neither workstream establishes vehicle safety or naval-system equivalence.
