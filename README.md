# CAN Bus Security Research

I study how message identity, timing, and temporal context affect benign-only CAN intrusion detection. The main comparison is a dense autoencoder and four configurations of one GRU autoencoder, with fixed splits within each dataset and a threshold frozen on benign calibration traffic.

## Final CSCI 710 research project

I presented this project at William & Mary on November 23, 2026. I tested how message identity, timing, and temporal context affect a CAN detector trained on normal traffic, then traced missed and false alarms back to individual fields.

- [Final paper (PDF)](research/reports/Paul_Mitchell_CSCI_710_Final_Paper.pdf) and [paper text](research/reports/Paul_Mitchell_CSCI_710_Final_Paper.md)
- [Final presentation (24 slides)](research/reports/CAN_Intrusion_Detection_Research_Presentation.pdf)
- [Full experiment matrix](research/reports/Experiment_Matrix.pdf) and [evidence index](research/evidence/update-20261118/README.md)
- [Field-level scoring code and test fixture](research/autonomous_detector/field_diagnostics/README.md)

| Held-out dataset | ID model attack-window recall | Clean-window false-positive rate |
| --- | ---: | ---: |
| Car Hacking | 94.42% | 0.85% |
| ROAD | 31.38% | 13.73% |

I fitted and calibrated the models separately on each dataset. The same ID configuration had the highest mean recall on both, but the false-alarm burden was much higher on ROAD. Adding timing to the sequence model raised fuzzing recall by 0.72 percentage points on Car Hacking and lowered it by 11.46 points on ROAD.

In a focal ROAD recording, scoring the coolant byte jointly detected all 43 changed frames. A control with the same individual bit frequencies detected zero. The joint score also raised zero alarms across 44,367 matching clean frames. All 43 changed frames repeated one value in one recording. For the reverse-light score, meeting the four recall requirements with one cutoff would flag at least 76 legitimate ON frames on the long clean drive. The 1% allowance was 72. The project finished with the whole-detector recall and F1 targets unmet.

<details>
<summary>Research checkpoints through November 18, 2026</summary>

## Research update - November 18, 2026

The [latest research update](docs/RESEARCH_PROGRESS_2026_11_18.md) includes completed field-level experiments through 022, the reviewed report, figures, and the experiment record. Start with the [11-page draft](research/reports/Paul_Mitchell_Draft.pdf), the [full report](research/reports/Paul_Mitchell_Full_Report.pdf), or the [separate experiment matrix](research/reports/Experiment_Matrix.pdf).

The joint-byte coolant component detected all 43 target frames in one original attack capture, with zero crossings among 44,367 matching clean observations. The later reverse-light score had high target recall but failed every clean ON stratum's 1% criterion. Experiment 022 established that any single cutoff meeting the four recall requirements would flag at least 76 of 7,245 long-drive ON observations, above the allowance of 72. Whole-detector recall and F1 targets remain unmet.

The [evidence checkpoint](research/evidence/update-20261118/README.md) includes per-run and per-family metrics, clean burden and event records, focal calibration and replay summaries, and source hashes. The [field-diagnostic modules](research/autonomous_detector/field_diagnostics/README.md) expose the score and input definitions with a small executable fixture.

![Reverse-light clean-state burden and cutoff bound](research/reports/figures/fig03_reverse_light_cutoff_bound.png)

The dated entries below preserve earlier decisions and work in progress at those checkpoints.

## Research update - November 4, 2026

The [current result index](docs/RESEARCH_PROGRESS_2026_11_04.md) connects the proposal findings, later negative detector experiments and the completed field-specific scoring test. It includes [330 per-seed metric rows](research/evidence/update-20261104/proposal-per-seed-metrics.csv) and a [numeric summary with source hashes](research/evidence/update-20261104/progress-summary.json). The field-specific test is complete: reverse-light targets crossed at 100% here, coolant targets remained missed, and three of six clean-component checks failed. The candidate was rejected. These are focal diagnostic results, not whole-detector recall/F1 or a successful improved detector.

The [joint-support diagnostic](docs/DETECTOR_JOINT_SUPPORT_2026_11_04.md) adds a source-linked 22-case failure table and verified byte/pair counts. A coolant bit combination absent from the examined benign populations appears in the missed attack. The earlier byte model already retained whole-byte states, so the next check traces its conditional probabilities and score aggregation before selecting a repair. No new detector improvement is claimed.

The project follows **Evaluating the Effects of Message Identity, Timing, and Temporal Context in Benign-Only CAN Bus Intrusion Detection**. My [corrected class-project baseline](https://github.com/pjmitchell7/can-bus-ids) remains the historical reference; its evaluation protocol differs from the research-project protocol here.

## Research checkpoint — November 3, 2026

The [November 3 technical checkpoint](docs/RESEARCH_PROGRESS_2026_11_03.md) records completed negative detector results and the next bounded experiment. Experiment 009 achieved high attack-window recall while falsely alarming on 91.42% of clean windows; its candidate failed. Full-fitting state counts rejected a sampler-only repair. No operational detector improvement is claimed.

Experiment 010 is testing fixed wire-coordinate density against matched bit prediction. Its first discovery draft was withdrawn; the current protocol and invented component tests are preserved in a [bounded experimental source snapshot](research/autonomous_detector/exp010/README.md). Actual-recording qualification and the complete nested pipeline remain unfinished. The [journey index](research/evidence/update-20261103/ENGINEERING_JOURNEY.md) preserves unsuccessful branches and archive recovery pointers.

## Research checkpoint — October 25, 2026

The latest detector engineering snapshot is in `research/autonomous_detector`, with review and execution receipts in `research/evidence`. Experiment 002 failed its calibration capability gate and was closed before test scoring. Experiment 003 changes conditional prediction capacity and tests elementary per-bit evidence. All three formal models (seeds 42, 43, 44) completed 20 epochs. The complete fitting bank and reference statistics passed independent artifact review.

The necessary fitting-only learning screen retained 87 common tasks across the three new models; this is not attack-detection evidence. Seven-capture scoring verification matched uninterrupted and fresh-process resumed scores, support, windows, history and traces exactly, and its result was independently reviewed. Full benign calibration has started under a reviewed serial launcher. The pure nine-channel candidate scoring kernel has passed source review; attack-test execution remains gated on complete calibration, witness checks and further actual pipeline verification.

No experiment 003 ROAD recall or F1 improvement has been established. Native signal groups remain an externally informed diagnostic, and practical alert budgets and independent confirmation remain unresolved. These limits also apply if the eventual research metrics pass.

Snapshot manifests in `research/evidence/source-update-20261025*.json` record exact published bytes. Receipt paths identify the original local execution workspace. Raw captures, model weights and numerical caches remain local. Unaccepted test-driver and window-metric implementations are excluded; their source contracts describe planned, gated work.

## Research checkpoint - October 23, 2026

**October 23, 2026 update:** the latest work tests change-based and cross-signal representations after a completed nine-model ROAD study found that more context increased family recall but substantially worsened false alarms and F1. See the [current research checkpoint](docs/RESEARCH_PROGRESS_2026_10_23.md), [comparison figure](docs/figures/completed-detector-comparison.png), and [research source snapshot](research/autonomous_detector/). Six follow-up models are trained; calibration is incomplete and no follow-up accuracy improvement has been established. Autonomous work is paused at the researcher's request.

![Completed detector comparison](docs/figures/completed-detector-comparison.png)

### Earlier work and decisions

**Current decision:** test whether enrollment on one vehicle/bus can identify unexpected extra messages across separately documented recordings, with explicit false alarms, misses, and coverage. The [next research plan](docs/CAN_FRESH_EVALUATION_PLAN.md) records why this narrower question follows the completed model studies and supervised replay.

The bounded [HCRL source review](docs/CAN_HCRL_INTAKE_DECISION.md) ended with insufficient evidence for the required independent recording groups. Seek existing authorized recordings and their collection history using the [advisor request](docs/CAN_RECORDING_REQUEST.md), which is drafted and unsent. No candidate is yet qualified. Operational usefulness still needs a specified recipient and alert/miss budget.

The [recording intake packet](docs/CAN_RECORDING_INTAKE.md) is ready for an advisor response, including a neutral source inventory and a clean-only analysis route. Its unknowns remain explicit; the existing checker does not by itself establish bus identity, matched conditions or independent sessions.

In the meantime, a [controlled synthetic mechanism study](docs/CAN_SYNTHETIC_MECHANISMS.md) completed 33 fixed CPU cases without training or threshold changes. Heavy 16x additions triggered the timing rule in all six constructed events; lower-rate events were often missed and depended on source/phase. Five actual payload substitutions changed 1,000 rows with exactly unchanged timing outputs; a sixth planned case had no mutable rows. Clean timing false flags were 85/12,285 windows overall, with one prefix above 1%. This is exposed-data development evidence, not fresh-recording validation.

A separate [payload invariant study](docs/CAN_PAYLOAD_INVARIANTS.md) completed 39 fixed CPU cases after its fixture gate. It checks contradictions with bits that stayed fixed in benign fitting traffic. Sixteen of 30 effective synthetic edits added attributed frame evidence, but only nine added a new whole-window alarm. Despite zero calibration alarms, it falsely flagged 16.02%, 62.00% and 91.04% of the three clean prefixes. Preserve this as a diagnostic baseline, rather than an alert channel. Representative normal recording context and signal definitions remain the next evidence needs.

- Car Hacking captures are prepared with training-only scaling and vocabulary, chronological benign splits, frame-level labels, and documented capture-end cutoffs.
- The dense model and four GRU configurations are implemented. A completed run is an experiment, not evidence that the detector is useful.
- [Saved-score analysis](docs/CAN_DIAGNOSTICS.md) explains the ten-epoch development baseline's near-zero DoS/Gear recall without retuning on test labels.
- The runner preserves configuration and source/data hashes, freezes calibration before test evaluation, records execution state, and exports per-family evidence.
- The [30-epoch dense baseline](docs/BASELINE_30_EPOCH.md) is complete for seeds 42, 43, and 44. Mean window recall is 99.06% for Fuzzy and 59.10% for RPM, but only 0.03% for DoS and 0.06% for Gear.
- The [30-epoch sequence comparison](docs/SEQUENCE_FIRST_RUN.md) is complete for seeds 42, 43, and 44. Mean attack-window recall is 99.24% for Fuzzy, 50.03% for RPM, 0.01% for DoS, and 0.31% for Gear; repeated seeds still share one capture split.
- The [ID-only GRU comparison](docs/ID_RESULTS.md) is complete for three seeds. It averaged 94.42% aggregate recall and detected all 1,200 attack episodes per seed, but aggregate test FPR averaged 4.09% and it recorded 38–48 false-alert episodes over the same 101.29 seconds.
- The [timing-feature GRU comparison](docs/TIMING_RESULTS.md) is complete for three seeds. It averaged 26.16% aggregate recall and 2.21% aggregate test FPR; high episode detection (98.67%) coexists with very low Gear and RPM window recall.
- The [combined ID-and-timing GRU](docs/COMBINED_RESULTS.md) is complete for three seeds. It averaged 31.15% aggregate recall, 2.90% aggregate test FPR, and 23–30 false-alert episodes over the same 101.29 seconds. The [five-model results](docs/MODEL_COMPARISON_RESULTS.md) summarize the completed 15-of-15 fits; independent ROAD evaluation and longer benign drives remain.
- The five-model, three-seed ROAD comparison completed from a frozen source snapshot. The [ROAD case studies](docs/ROAD_CASE_STUDIES.md) explain one detected attack, a miss, a benign false alarm, and a controlled monitor fault; the [preparation record](docs/ROAD_DATASET.md) documents labels, splits, exclusions, and one-vehicle limits.
- AutoHack C-CAN has a completed five-variant, three-seed comparison on one vehicle's independent sessions. The [family analysis](runs/can/autohack-c-can-window-mask-v1-20260924/autohack-family-results/summary.md) reports weak `Spoofing` recall and calibration/test false-positive behavior; it is not a CARLA or vehicle-safety result. See [AutoHack import notes](docs/AUTOHACK_IMPORT.md).
- The completed cross-vehicle set_01 comparison used benign Impala fitting/calibration and held out Silverado attack captures. It found no useful zero-shot detector tradeoff: ID/combined reached 100% attack-window recall while falsely flagging 100% of Silverado negative windows; timing reduced that FPR to 5.20% but recalled only 1.95% of attacks. See [the results and limits](docs/CAN_TRAIN_AND_TEST.md) and [the local capture report](runs/reports/can-train-test-set01-cross-vehicle-v1-retry-20260924/summary.md).
- A clean-Silverado follow-up reused the same frozen models and Impala thresholds on two attack-free Silverado captures (93,959 windows total). Timing had the lowest window FPR at 4.86 ± 1.01%, but its merged false-alert rate was still about 5,201/hour; the other variants flagged 90–100% of clean windows. The source files are distinct captures, but their drive/session independence is undocumented. See [the follow-up results](runs/reports/can-train-test-set01-silverado-clean-v1/summary.md) and [method and limits](docs/CAN_TRAIN_AND_TEST.md).
- The next frozen-model check covered Forester and Traverse traffic: 30 target captures and 892,866 windows per model/seed, with the original Impala weights and thresholds. Timing kept clean FPR near 2% but recalled only 15–21% of attack windows; higher-recall variants produced 34–100% false-positive rates depending on the vehicle. No variant showed a useful cross-vehicle tradeoff. One source trace required a documented 6 ms timestamp reorder bound. See [the detailed results](runs/reports/can-train-test-set01-forester-traverse-v1/summary.md) and [method and limits](docs/CAN_TRAIN_AND_TEST.md).
- The three-vehicle leave-one-vehicle-out comparison completed and verified all 45 runs across three held-out vehicles, five variants, and three seeds. No variant gave a consistently useful recall/FPR tradeoff: ID-only reached at least 99.94% attack-window recall but also about 100% FPR on target negative windows; timing held target clean FPR to 0.25% on Forester and 1.07% on Traverse while recalling 19.31% and 14.13% of attacks, respectively. These are exploratory results on previously inspected public captures, not CARLA, live-CAN, or safety validation. See [the measured results and limits](docs/CAN_LOSO_COMPARISON.md) and [the verified paired report](runs/reports/can-train-test-set01-loso-v1-20260925/summary.md).
- A post-hoc target-benign threshold comparison reuses the frozen LOSO scores. It lowers clean false positives to about 1% on these captures but sharply reduces attack recall, so it does not solve cross-vehicle detection. See [the method and limits](docs/CAN_ONBOARDING_COMPARISON.md) and [the saved-score report](runs/reports/can-loso-onboarding-v1-20260929/summary.md).
- A saved-score audit then compared attack families against a separate target clean capture and stratified outcomes by unfamiliar CAN-ID share. It found stronger score separation for systematic attacks in the Forester and Traverse files, weak results for most other families, and no evidence that unfamiliar IDs cause the score shift. It used all 45 frozen runs and did not train models. See [the audit and limits](docs/CAN_LOSO_SIGNAL_AUDIT.md) and [the generated tables](runs/reports/can-loso-signal-audit-v1-20260929/summary.md). A [coverage supplement](runs/reports/can-loso-signal-audit-supplement-v1-20260929/summary.md) separates unfamiliar attack IDs from unfamiliar benign background IDs and rechecks the saved GEM tampering misses.

The per-ID timing pilot is now implemented and evaluated on the previously inspected ROAD split, with the [checksummed report](runs/reports/road-per-id-timing-v1-20260929-final-v2/summary.md). It reached 0.28% unconditional attack-window recall at 0.33% pooled clean FPR, but none of 22 attributable event hits identified the annotated target CAN ID; original fabrication recall also did not exceed its derived masquerade pairs. Treat this as a negative mechanism result, not fresh validation. It used saved timing-GRU scores and CPU analysis only, with no new training or CARLA.

The [v2 timing comparison](docs/ROAD_TIMING_V2_RESULTS.md) tested the source-semantics correction and exact source timestamps. Excluding ROAD's merged filler ID changed the cutoff, but attack-window recall remained 0.324% at 0.646% clean test FPR; exact timestamp arithmetic made no difference to test decisions. The report also corrects event-onset delay. This remains offline analysis of previously inspected single-vehicle data, not live CAN, CARLA, or safety validation.

The current system evaluates CAN captures offline. No production vehicle deployment or live detector-to-CARLA connection is implemented.

The author-linked CAN-MIRGU intake is complete at the file and annotation-consistency level. All 48 capture files (5,903,014,187 Drive-advertised bytes) were acquired, size-checked, locally hash-recorded, and structurally scanned across 126,663,326 frame rows. No malformed records or within-file timestamp backsteps were found. The VehicleSec paper documents the trailing frame label as 0=benign and 1=attack, and every positive label in the 36 attack captures falls within its metadata interval union. This is source and label consistency, not detector performance. The [intake report](docs/CAN_MIRGU_INTAKE_RESULTS.md) records the measures, caveats, and next decision; machine reports are under runs/reports/can-mirgu-drive-intake-20260930/ and are ignored by Git.

This is still one anonymized vehicle. The paper describes benign public-road collection over six weeks and attacks on a proving ground, so environmental differences may confound detection. Five real/masquerade pairs share matching first and last 256 normalized record bodies, with line-ending differences ignored, and must be grouped. The six benign day folders are provisional grouping units, not verified independent sessions. The UCI deposit's CC BY 4.0 terms do not establish the license or byte identity of the separate Drive files. No learned model was trained; the per-ID timing rule and whole-bus density comparator were scored offline. No CARLA or live-hardware evaluation occurred. The [CAN-MIRGU timing protocol](docs/CAN_MIRGU_EVALUATION_PROTOCOL.md) was frozen and evaluated: fit on Day 2, calibrate on Day 3, and evaluate clean Days 1/4/5/6 plus separately reported attack populations. Day 1 stays with the suspension files because their saved time ranges suggest shared recording context. The completed CAN-MIRGU comparison found per-ID timing reached 78.35% real-attack-labeled-window recall at q99 with 1.424% pooled clean FPR; at q99.9, the whole-bus comparator had 0.077% pooled clean FPR but only 0.34% real-attack recall. See [measured results and limits](docs/CAN_MIRGU_TIMING_RESULTS.md).

The generic [inventory and partition checker](docs/CAN_NEXT_MILESTONE.md) remains not_ready for its placeholder example. That means the example inventory does not declare evidence-backed capture assignments; it does not mean the acquired files failed structural review. The checker validates declarations and references, not truth or session independence. The earlier UCI wrapper remains unusable, while the author-Drive files are recorded as a distinct source. The metadata duplicate interval is preserved; its two values were both retained in the label-consistency review, but their subattack semantics remain unresolved. Choose a fresh output name for each checker run:

```powershell
.\.venv-road-gpu\Scripts\python.exe -B -m scripts.audit_can_capture_inventory --inventory examples/can_capture_inventory_template.json --out runs/reports/can-mirgu-inventory-07
```

</details>

## Security engineering track

The [CAN-MIRGU acceptance and reporting review](docs/CAN_MIRGU_ACCEPTANCE_REVIEW.md) is complete: 59 synthetic acceptance checks and 11 reporting-audit fixtures passed. A separate saved-output report corrects density coverage and constant-control details while preserving all original headline metrics. The earlier run remains exploratory because its fixture gate was not executed before scoring. Future evaluations now require that gate and retain calibration, coverage, trigger, source, and recovery evidence. No real-capture rescoring or training occurred in this review.

The [supervised passive replay](docs/CAN_SUPERVISED_REPLAY.md) is implemented and verified on Windows. Its separate scorer and writer processes expose delays, queue losses, unavailable results, and evidence delivery without sending vehicle commands. All 113 focused acceptance checks passed. Historical adapter parity matched all 635 windows exactly; the installed replay returned 503 matching scores and explicitly recorded 132 queue expirations. Completion means reconciled work and verified child shutdown, not complete scoring coverage. Fresh, independently documented clean/attack sessions remain the next research evidence goal; another sweep of exposed captures would not provide that evidence.

The [supervised timing adapter](docs/CAN_TIMING_SUPERVISED_REPLAY.md) is implemented and verified. All 136 focused checks passed; 24,576 exposed ROAD rows and 762 native windows matched the original timing arithmetic, and the installed replay returned all 762 scores without losses or restarts. The prefixes contained no labeled attacks, so this establishes engineering parity only. Eligible timing evidence is reported separately from whole-window support; existing runtime modules and historical evidence remain preserved.

Alongside the fixed model comparison, I built a passive recorded-frame monitor with separate model decisions, training-vocabulary coverage, and processing health. A malformed frame, incomplete window, unfamiliar ID, or unavailable scorer must remain visible in the evidence. Alerts do not issue vehicle commands.

- [Security engineering plan](docs/SECURITY_ENGINEERING.md): scope, threat assumptions, separate error and timing requirements, and evidence still needed.
- [Passive replay](docs/CAN_REPLAY.md): package a completed model and replay recorded prefixes through the monitoring boundary.
- [Recorded replay results](docs/MONITOR_REPLAY_RESULTS.md): 997,775 frames processed with distinct model decisions, coverage warnings and monitor state.
- [Monitor contract](docs/CAN_MONITOR.md): bounded state, health events, and integration limits.
- [Research claims](docs/RESEARCH_CLAIMS.md): what current results support and what remains unproven.

The replay is a research tool. The original synchronous monitor retains its nine deterministic checks; the new 113-check acceptance suite additionally covers selected process, protocol, overload, recovery, writer, and artifact-failure cases. This is bounded fixture evidence, not a full-load or live-bus assurance result. Independent capture evaluation and a vehicle-specific response policy remain separate milestones.

## Research comparison

| Configuration | Sequence processing | Categorical ID | Bus and per-ID timing |
| --- | --- | --- | --- |
| `dense` | Flattened dense reference | Numeric code | No |
| `sequence` | GRU | Numeric code | No |
| `id` | GRU | Embedding + categorical prediction | No |
| `timing` | GRU | Numeric code | Yes |
| `combined` | GRU | Embedding + categorical prediction | Yes |

The primary outcome is **per-attack window recall at a threshold calibrated to a 1% benign false-positive target**. I also report held-out benign FPR, precision, F1, precision-recall curves, false-alert episodes per hour, episode detection and delay, seed variability, and batch-one forward-pass latency. The holdout FPR is measured, not forced to equal the calibration target.

Dense-to-GRU comparisons change architecture. The within-GRU runs compare configurations, not isolated feature switches: `sequence` already includes a standardized numeric vocabulary code; `id` and `combined` replace it with a 16-dimensional embedding and add a categorical prediction head, loss, and parameters. Timing variants add two dimensions and change the averaging of reconstruction error. An improvement cannot be attributed to one feature alone. ROAD was trained and calibrated separately; its results are a dataset replication, not a transfer claim.

## Environment and data

The CAN pipeline uses Python 3.12, NumPy, and PyTorch. From this repository in PowerShell:

```powershell
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements-can.txt
```

A CPU build is sufficient for the dense model. A GPU can speed up the larger GRU study. Each run records the actual software versions, device and thread count.

Prepare a dataset once, into a new directory:

```powershell
& .\.venv\Scripts\python.exe -m cavlab.can_experiment prepare --manifest examples/car_hacking_manifest.json --out data/processed/car_hacking
```

Preparation refuses a nonempty output. Keep source captures and generated data out of Git. See [Data format](docs/DATA_FORMAT.md), [Capture audit](docs/CAPTURE_AUDIT.md), and the [frozen comparison protocol](docs/CAN_PROTOCOL.md).

Prepare the external AutoHack C-CAN session and validate its inputs/loaders without training:

```powershell
& .\.venv\Scripts\python.exe -m scripts.prepare_autohack_dataset
```

See [AutoHack import notes](docs/AUTOHACK_IMPORT.md) for the split policy, class mapping, ID-radix assumption, and limitations.

After a completed AutoHack study, validate the saved score/label alignment and report attack-family window recall from the preserved test-label sidecar:

```powershell
& .\.venv\Scripts\python.exe -m scripts.summarize_autohack_families --study runs/can/autohack-c-can-window-mask-v1-study
```

## Run a comparison

Preview the full 15-run plan without starting training:

```powershell
& .\.venv\Scripts\python.exe -B -m scripts.run_frozen_can_study --data data/processed/car_hacking --out runs/can/comparison-01
```

Add `--run` to execute it. Use `--variants sequence id timing combined` to run only the four GRU variants. The [source-snapshot launcher](docs/CAN_FROZEN_STUDY.md) copies the implementation before loading it and writes the child study beneath `results/`. A new study directory is required; existing evidence is never overwritten. Each child run saves its exact settings and status. The sequence-repeat and nine-run feature-comparison studies completed with child exit code 0 and unchanged source hashes. Interruption and failure-cleanup paths remain unverified.

A single configuration can also run directly:

```powershell
& .\.venv\Scripts\python.exe -m cavlab.can_experiment run --data data/processed/car_hacking --variant dense --seeds 42 43 44 --epochs 30 --device cpu --threads 2 --out runs/can/dense-01
& .\.venv\Scripts\python.exe -m cavlab.can_experiment summarize --runs runs/can/dense-01/car_hacking/dense --out runs/analysis/dense-01-summary
```

Summaries require completed runs with matching data, source, protocol and training settings. They report mean, sample standard deviation and the number of defined values. `--allow-legacy` explicitly permits a labeled summary of old development outputs; it cannot make their provenance complete.

For failure analysis using existing scores:

```powershell
& .\.venv\Scripts\python.exe -m cavlab.can_diagnostics --run runs/dev/can10/car_hacking/dense/seed-42 --data data/processed/car_hacking --out runs/analysis/dense10-review
```

## Interpreting the evidence

The existing benign recording is short and supplies all three benign splits. Overlapping windows and repeated random seeds do not create independent drives. False-alert rates should be read with their observed exposure, and timing features may reflect differences between capture environments. The diagnostic findings motivate the predeclared comparisons; they are not a reason to select a threshold against held-out attacks.

The repository tracks the methods, selected evidence, and measured findings. The dataset links below provide the source recordings. Detailed run artifacts are in the project archive.

## References

- [Corrected baseline repository](https://github.com/pjmitchell7/can-bus-ids)
- [HCRL Car-Hacking Dataset](https://ocslab.hksecurity.net/Datasets/car-hacking-dataset)
- [ROAD dataset description](https://doi.org/10.1371/journal.pone.0296879)
- [ROAD dataset archive](https://zenodo.org/records/10462796)
- [AutoHack dataset description](https://mose.kookmin.ac.kr/mose/AutoHackDataset.do)
- [AutoHack dataset archive](https://zenodo.org/records/20321379)
