# Controlled CAN timing and payload mechanism study

## Purpose and stopping point

While requesting separate vehicle recordings, use a bounded development experiment to determine what the existing timing rule can observe. Add messages at known rates to an unchanged clean counterfactual, then separately change payload bytes without changing message timing. Finish with a measured report and one research decision. No neural training or outcome-driven threshold, target, phase, or rate changes are permitted.

This study uses previously examined ROAD data. It cannot replace independent recording sessions, actual hardware attacks, or a live passive-monitor evaluation. CARLA is not involved. Changed bytes are synthetic perturbations, without decoded vehicle signals, ECU checksum validation, arbitration, or physical consequences.

## Frozen design

- Reuse the `filler_excluded_float` benign-fit profile and frozen q99 higher-quantile cutoff from ROAD timing v2: `0.9370691548971514`. This deliberately preserves an existing operating point. The proposed fresh-data study's q99.5 primary operating point is a different future contract, not silently substituted here. No new calibration is performed.
- Reuse the historical whole-bus rate cutoff of `3193.5938893656107` frames/s. Native rate is `(64-1)/(last-first timestamp)`, with strict greater-than decisions. The per-ID timing score is `max(0,1-observed interval/benign-fit median)`, also with a strict greater-than decision.
- Minimum profile support is 100 intervals. Gaps above one second reset history. ID 4095 (`0xFFF`) is excluded from individual-ID eligibility because of ROAD's anonymization, while its rows remain in chronology, windows, and exposure.
- Use the first 131,072 rows of all three existing clean test captures. Each excerpt starts at source row zero, preserving predecessor history from the actual capture boundary. It is a prefix, not a full or independent new session. Report omitted tails and first observations explicitly.
- Select two supported nonexcluded IDs with fit median at least 5 ms, descending fit interval count and ascending numeric ID as tie breaker. The frozen fit selects decimal IDs 1760 and 14. This selection does not use evaluation scores. A target absent from an excerpt stays unavailable, without replacement.
- Plan one burst per case at one third of the excerpt's elapsed timestamp span, lasting two seconds or 20% of the span, whichever is shorter. A source gap above one second overlapping the planned burst makes the event unavailable. Never relocate a burst after seeing results.
- Add periodic messages at 0.25, 1, 4 and 16 times the target's benign-fit cadence. The additional-message period is `fit median / multiplier`; first insertion occurs half a period after onset. Generation is independent of actual target arrival times. Original rows precede added rows at timestamp ties. Added payload/DLC come from the target's first original row; saved derived timing fields are not used by the scorer.
- In separate payload cases, XOR the first payload byte with `0x80` on target rows with nonzero DLC during the same planned interval. Preserve every timestamp, identifier, DLC, original row position and all other fields.

The fixed grid is three controls, 24 insertion cases, and six payload cases: 33 cases total. Deterministic fixture acceptance, configuration hashes and code hashes are saved before scoring real excerpts. Inputs are verified against whole-file hashes. No random seeds or GPU are needed.

## Measurements and counterfactuals

Native windows contain 64 consecutive rows with hop 32. Insertions change window membership and counts. Native alarm overlap with an added or changed row is reported as overlap, not causal detection.

The primary paired view anchors each original 64-row window to its first and last retained original rows. Its augmented membership includes arrivals between those boundaries. The original timestamp span is unchanged, but an augmented window can contain more arrivals and therefore more opportunities for a maximum score. Its bus-rate comparator uses `(membership count-1)/span`, a variable-row paired view distinct from the native 64-row rate.

Frame attribution includes every eligible crossing, not just the maximum ID in a window. Save crossings on injected rows; retained target successors whose predecessor became injected; newly crossing successors versus the same eligible original row; already-crossing target rows; unrelated-ID crossings; and unavailable clean counterfactuals. Only injected crossings and newly crossing eligible successors count as attributed timing hits. A pre-existing background alarm does not establish an attributed hit. New paired alarms are a separate count from new target evidence inside an already-flagged window.

Positive opportunities are windows whose declared membership contains at least one added or payload-changed row. Unavailable opportunities remain in the all-opportunity denominator. Any attributed successor outside this opportunity definition is separately visible. Save recorded-clock onset-to-crossing delay for each event, including missed events, without calling it processing or end-to-end detection latency.

Report clean false-alert fractions, finite/unavailable windows, unwindowed tails, connected alert episodes, occupied alert time and observed timestamp exposure. Episode rates from short overlapping-window excerpts are descriptive retrospective quantities, not delivered notifications or future driving predictions. Payload cases must have bitwise-identical timing frame outputs and identical windows and decisions to the control, including unavailable values. An existing alarm overlapping a payload change is not payload detection.

ROAD's documented timestamp accuracy is 100 microseconds. Synthetic schedules do not demonstrate physically realizable bus arbitration or accuracy below that resolution. Float timestamp arithmetic is inherited from the frozen comparison.

## Reproduce

From the project root, using the CPU replay environment:

```powershell
.\.venv-can-replay-cpu\Scripts\python.exe -m scripts.evaluate_can_synthetic_mechanisms --accept-only --config examples\can_synthetic_mechanisms_v1.json --receipt runs\reports\can-synthetic-mechanisms-v1-fixtures-20260930.json
.\.venv-can-replay-cpu\Scripts\python.exe -m scripts.evaluate_can_synthetic_mechanisms --config examples\can_synthetic_mechanisms_v1.json --source-root . --receipt runs\reports\can-synthetic-mechanisms-v1-fixtures-20260930.json --out runs\reports\can-synthetic-mechanisms-v1-20260930
```

Existing output directories are refused. Preserve failed or partial output and use a fresh directory if code changes. The acceptance receipt must match the exact configuration and implementation hashes.

Source commit at design capture: `6431985eb43f03727ae0ca7bfe8df2c85b8c4693`, with substantial existing uncommitted work. The study records dependency hashes; this commit alone does not reproduce those uncommitted components. The CPU environment records Python and NumPy versions and shares some dependencies with the existing environment; it is not a fully locked deployment image.

## Results, 2026-09-30

The fixed grid completed with external process exit code 0: all 33 cases have complete artifacts. The frozen acceptance gate passed 23 invented-fixture tests plus strict-cutoff equality, saturated calibration, label-blind scoring, attribution/export wiring, paired-anchor count and saved-array round-trip checks. The runner verified source/configuration/receipt/implementation hashes again before recording completion. Independent saved-artifact review is recorded separately after completion.

### Added-message mechanisms

| Additional rate relative to fit cadence | Events with attributed crossing inside burst | Paired attributed opportunities | New whole-detector paired alarms | New paired bus-rate alarms |
| --- | ---: | ---: | ---: | ---: |
| 0.25x | 2/6 | 51/490 | 51 | 0 |
| 1x | 1/6 | 76/706 | 76 | 14 |
| 4x | 5/6 | 533/712 | 529 | 68 |
| 16x | 6/6 | 712/712 | 704 | 588 |

These are six constructed events per rate on the same three clean prefixes and two targets, not six independent attack acquisitions. Opportunity counts differ because sparse additions occupy fewer windows. The paired view retains original timestamp anchors but gains arrivals; native window membership also shifts. Do not interpret the table as a general recall estimate or a statistically independent sample. The full per-case native and paired denominators, clean finite nonflagged opportunities and score arrays are saved in the report directory.

All six 16x events triggered: each case added 3,198 messages over two recorded seconds, approximately 1,599 extra messages/s. Across those cases, 19,182 of 19,188 inserted frames crossed the cutoff; the first added frame in each event did not. This is structurally expected: uniform 16x arrivals approach score `1 - 1/16 = 0.9375`, just above the frozen cutoff `0.9370691548971514`. It demonstrates this rule on a prescribed schedule, not broad attack resilience.

At the lower rates, phase and source behavior matter. In the long driving prefix, 1x additions to ID 1760 caused 49 newly crossing retained successors, even though no inserted frame itself crossed; 1x additions to ID 14 in the same prefix caused no attributed crossing. ID 14 had no original messages within the dyno burst, so its payload case changed nothing and its injection cases represent synthetic transmission during that absence. The bus-density comparator produced no new paired alarms on the dyno prefix even at 16x, illustrating dependence on overall traffic density.

Across all insertion cases, there were zero unknown clean counterfactual crossings and zero attributed successor crossings after the event end. Non-target retained timing scores and flags matched their clean counterparts exactly. Existing unrelated/background alarms were not promoted into target-attributed hits.

### Payload blind spot

Five of the six payload cases each changed 200 actual rows, for 1,000 changed rows total. Every frame score/flag and every native window/decision was identical to its control. ID 14 in the dyno burst had zero mutable rows and therefore provides no payload-detection evidence. The files retain its zero-opportunity denominator instead of calling it a successful mutation.

Some real payload changes overlapped existing alarms: one dyno ID-1760 window and two windows in each diagnostics payload case. Those are background-alarm overlaps, not detection of the changed bytes. No semantics, signal plausibility, checksums or physical attack effects were evaluated.

### Clean false-alert burden

| Original clean prefix | Timing false flags / all windows | Timing FPR | Bus-rate FPR | Observed support seconds | Connected timing episodes | Occupied alert seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dyno benign anomaly | 53/4095 | 1.294% | 0.293% | 152.820513 | 22 | 2.928309 |
| Driving diagnostics | 14/4095 | 0.342% | 0.049% | 54.757304 | 7 | 0.282456 |
| Long driving | 18/4095 | 0.440% | 2.271% | 54.796599 | 8 | 0.323700 |

Overall clean timing false flags were 85/12285 (0.692%), but the dyno prefix exceeded 1% and the bus-rate comparator exceeded 2% on the long-driving prefix. A benign calibration quantile is not a false-alarm guarantee across recording conditions. The prefixes contain 393,216 original rows and 262.374416 observed support seconds after subtracting source gaps. Episode rates range from approximately 460 to 526/hour on these short excerpts; these are retrospective unions of overlapping flagged-window spans, not operator notifications or future driving predictions.

All 12,285 clean windows have finite timing decisions and all prefix rows are covered by complete native windows, but none of those windows is fully covered at the individual-ID level. ROAD filler rows remain present and are ineligible; first observations are also unscored. Clean eligible frames are 119,887, 122,698 and 122,698 by capture. Counts and flags make that partial coverage visible. Dyno has a source gap (two native windows cross it), which resets timing history; its planned burst did not overlap the gap.

### Runtime and reproduction evidence

The entire offline run took 44.887 wall-clock seconds. Each whole-prefix `score_capture` call took 0.189 to 0.235 seconds on this CPU environment. That scope includes frame and window output construction and excludes transforms, analysis and file IO. It is not individual-arrival, end-to-end monitor or deployment latency. No GPU, neural fitting, model seeds or calibration tuning were used.

Frozen configuration SHA-256: `a1dbd29d7cec6b524cc834c109d66ddb6cda7f2786497dabd0d83e6d4a87d9b4`. The report contains configuration, input hashes, implementation snapshots, fixture receipt, 33 per-case score archives and 33 per-case summaries. Each archive passed a round-trip byte/value check. The original run checksums are preserved; post-run evidence has a separate checksum list.

### Decision

Keep this rule explicitly scoped to early-arrival timing evidence. It does not cover payload integrity, and slower extra-message schedules can evade it. More neural training or threshold optimization is not justified by this exercise. The next research gate remains acquisition/qualification of independently documented same-vehicle recordings and matched controls. A future payload-aware channel needs its own signal/format assumptions, clean false-alert budget and frozen counterfactual evaluation; this study does not implement or validate one.

The passive supervised-replay boundary is unchanged. This experiment does not integrate the timing rule into a live monitor, send control commands, use CARLA, validate vehicle safety or establish fleet-wide generalization.
