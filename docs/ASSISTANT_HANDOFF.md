# Assistant handoff: CAN Bus Security Research

Captured and verified: **2026-10-03**, America/New_York; verification receipts use UTC. This packet reconciles the available conversation, current source, existing results and the other assistant's completed October 3 replay extension. No new research experiment, recorded replay, training, acquisition or threshold tuning was performed to prepare this handoff. Fixture regression and read-only saved-artifact verification were performed.

## 1. Repository and preservation

- Intended repository: **https://github.com/pjmitchell7/cav-security-lab**, verified **PRIVATE**, with authenticated push access. Keep it private.
- Published branch: **`handoff/can-security-2026-10-03`**. Do not merge it into `main` automatically.
- Verified code/configuration/test/research snapshot commit: **`33f3cdbce2c4fd1421722b1a379a090753b25bc3`**. The handoff document is a subsequent documentation commit on this branch. The final publication receipt supplies that branch-tip SHA; the document deliberately identifies the preceding code commit to avoid referring to its own unknown hash.
- Current working project: **`C:\Users\mitch\Documents\cav-security-lab`**. Source remote: `https://github.com/pjmitchell7/cav-security-lab.git`; source branch: `main`; source HEAD: **`6431985eb43f03727ae0ca7bfe8df2c85b8c4693`**.
- At capture, source status had **145 pending entries and zero staged entries**. HEAD alone therefore did not identify the evaluated implementation. The publication snapshot includes the reviewed pending code, tests, configurations and research documentation. The source branch, index, Git settings and existing file bytes were preserved; only the requested new `docs/ASSISTANT_HANDOFF.md` is added locally.
- Publication used a separate clone with clone-local `core.autocrlf=false`, explicit reviewed paths, ordinary commits and a normal branch push. No force push or merge into `main`.
- The older class-project baseline is **`C:\Users\mitch\Downloads\can-bus-ids`**, remote `https://github.com/pjmitchell7/can-bus-ids.git`. On verification it was on `research/stage1-calibration-audit`, HEAD `b37ff876667c108d08052c7045226f7c79e2e598`, with separate pending stage-one work. It was read only for identification, and is **not** the project or publication destination for this handoff.

The other assistant's chat, “Continue CAN security research,” was idle with a completed turn before snapshotting. Its final receipt says no task-owned commands remained running. Its attack-check script, tests, report and documentation were preserved. This is evidence about that task's completion, not an exhaustive operating-system process inventory.

The publication review covered 185 existing candidate files. Personal correspondence, raw data, run outputs and environments were excluded. Publication-only README/research notes reconcile dated plans and remove links to an omitted advisor email draft; source originals remain unchanged. Small aggregate result records and a sanitized [continuation evidence index](results/continuation-evidence-20261003.json) are included. Git line endings are preserved for byte-sensitive runtime hashes.

## 2. Research identity, question and constraints

The displayed project name is **CAN Bus Security Research**; the package/repository is `cav-security-lab`. The proposal is **“Evaluating the Effects of Message Identity, Timing, and Temporal Context in Benign-Only CAN Bus Intrusion Detection.”** The broader goal is trustworthy evidence for defensive decisions about suspicious vehicle messages. It is currently an **offline recorded-CAN research and engineering platform**, not an operational autonomous-driving defense system.

The latest approved research question is narrower:

> After enrollment on normal traffic from one identified vehicle and bus, can an early-arrival detector identify unexpected extra messages in separate recordings under comparable benign conditions?

The recipient is a researcher reviewing traces. Acceptable alert burden, missed-event budget and delivery deadline have **not** been defined. A calibration quantile is an experimental operating point, not an operational requirement.

Why we narrowed it: cross-vehicle studies repeatedly confused unfamiliar normal traffic with attacks; retrospective onboarding reduced false alerts while losing attack recall. More architecture/seed optimization on already inspected data would not establish independent generalization. One enrollment scope and an interpretable observable mechanism let the next evaluation reach a supported, negative or insufficient-evidence decision. The broad proposal remains the motivation; the narrow milestone does not promise a performance breakthrough.

Approved constraints and decisions:

1. Keep fitting benign-only, calibrate on separate benign acquisition groups, freeze cutoffs before final evaluation labels, and retain entire acquisition/derivative groups in one partition.
2. Qualify vehicle, bus, session history, lineage, recording conditions, annotations and data-use terms before another confirmation evaluation. Filenames, folder names, seeds and windows do not establish independent sessions.
3. The next qualified comparison's **primary point is per-ID timing q99.5**, selected before candidate scores. q99, q99.9, whole-bus density and constant controls are secondary; they cannot rescue a failed primary claim by post-hoc selection.
4. Require at least two predeclared independent attack acquisition groups with matched clean controls and target IDs, plus separate benign fit/calibration and at least two clean evaluation groups. These minima are design floors, not a statistical power guarantee.
5. Keep unavailable/unsupported attack opportunities in unconditional denominators. Check target attribution separately from overlap with an attack interval. Freeze matching and uncertainty bounds before scores; see [the full decision criteria](CAN_FRESH_EVALUATION_PLAN.md#predeclared-research-decision).
6. Separate detector usefulness from processing reliability. Implement passive supervision and exact parity without changing historical detector behavior. Do not connect research scores to actuator commands.
7. No additional neural training, GPU requirement, public-data sweep or CARLA renovation is the current next step. The owner handles advisor contact; do not generate or send another follow-up email automatically.

## 3. Exactly where work stopped

The supervised timing integration is complete. The October 1 corrected run established exact parity on 762 windows from six 4,096-row prefixes, with 22,394 eligible arrivals and no processing losses or restarts. **All selected windows had zero attack labels**, including prefixes from attack-named files. Public labels are not independently verified ground truth. Attack recall was undefined, not zero or successful.

The other assistant then finished an **additive attack-bearing engineering check** on October 3. It added `scripts/check_can_attack_replay.py`, eight tests in `tests/test_can_attack_replay.py`, [its report](CAN_ATTACK_BEARING_REPLAY.md), and a follow-up link in [the timing integration report](CAN_TIMING_SUPERVISED_REPLAY.md). The final handoff receipt records completion and no commits/pushes by that task.

| Latest saved replay population | Rows | Windows | Attack-positive windows | Positive alarms | Misses | Negative alarms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Three clean prefixes | 12,288 | 381 | 0 | 0 | 0 | 0/381 |
| `correlated_signal_attack_1` | 81,262 | 2,538 | 1,625 | 2 | 1,623 | 0/913 |
| Its derived masquerade | 79,176 | 2,473 | 1,560 | 2 | 1,558 | 0/913 |
| `correlated_signal_attack_2` | 69,657 | 2,175 | 1,666 | 12 | 1,654 | 0/509 |
| Total | **242,383** | **7,567** | **4,851** | **16** | **4,835** | **0/2,716** |

Measured unconditional positive-window recall: **16/4,851 = 0.330%**. Standalone clean-prefix alarms are **0/381**; attack-capture negative-background alarms are separately **0/2,335**. Short clean prefixes do not establish representative clean-driving FPR. All 7,567 windows returned timely finite results with exact native/replay agreement, no missing/duplicate windows or restarts. There were 7,573 acknowledged evidence events, including six capture summaries, and clean supervisor/scorer/writer exits.

Three declared injection intervals had an overlapping alarm. Their recorded-clock first-alert delays were 0.285403, 0.284384 and 6.846420 seconds. **No alarm window had an attack-labeled current frame producing the maximum timing score**, including tied maxima. Two maximum-ID memberships included target `0x6E0`, but the score-producing current frames were benign-labeled. This does not isolate cause: an interval depends on its predecessor too, and that predecessor's label was not classified by this audit. Injection could affect later legitimate arrivals. Window overlap, ID membership and causal attribution are different claims.

The 73.418-second bench wall time included 70.361 seconds of backpressure pauses. “Timely” is relative to this throttled offline bench; it does not show live-bus deadline compliance. Sixteen alarm windows are not sixteen delivered operator notifications.

### Difference from the approved fresh-evaluation plan

The new check reused the historical **ROAD q99 cutoff `0.9370691548971514`**, existing profile, timestamp arithmetic, queues, deadlines and backpressure. It replayed the same first three Python-alphabetical attack captures **in full**, while retaining the three clean prefixes. Their first positive rows, 21,991/21,991/16,342, explain the original zero-positive prefixes.

This was an exposed-data engineering extension, not the planned q99.5 independent-recording confirmation. It changed neither the research question nor the acquisition gate. Original/derived masquerade recordings are not independent confirmation. No new training, retuning, recording acquisition, advisor communication or architectural change occurred. The supported result is that replay preserved the rule's weakness without measured transport loss; the mechanism remains under investigation.

## 4. Architecture and why each boundary exists

### Neural research pipeline

Recorded frames → validated import/manifest → structured row arrays → benign-fitted vocabulary/scaling → complete 64-row windows advancing by 32 → model anomaly score → separately benign-calibrated cutoff → held-out label comparison and capture/family reports.

- **Parse/validate:** preserve timestamp units, chronology, ID radix, DLC, payload, original rows and labels; bad input can silently manufacture a result.
- **Window:** temporal patterns require context. Overlapping windows create dependence and a buffering delay; they are not independent observations.
- **Fit on benign traffic:** learn normal behavior rather than particular labeled attacks. Labels are excluded from the loss and benign preprocessing fit.
- **Calibrate separately:** choose an alarm operating point without fitting the final attack outcomes. Benign calibration is still vulnerable to contamination or incomplete operating conditions. Supervised development on separate labeled data is not inherently invalid; tuning on the final test labels would be leakage.
- **Evaluate on separated recordings:** measure both misses and clean alert burden, with exact denominators, rather than relying on accuracy alone.

The principal comparison used five variants, seeds 42/43/44 and 30 epochs: dense, sequence GRU, ID-aware GRU, timing GRU and combined GRU. Dense widths are 640→128→64→32→64→128→640. The GRU uses encoder/decoder hidden size 128 and latent size 64. Batch size 256; learning rate 0.001. Continuous reconstruction uses MSE; ID-aware variants add 0.2× categorical ID cross-entropy and a 16-dimensional embedding. Eight payload bytes, DLC and numeric vocabulary representation form the base features; timing adds `log1p` bus and same-ID intervals. Variants differ in architecture/features/loss, so this is not a clean causal feature ablation. Seeds measure fitting variability, not new drives.

### Current interpretable timing rule

For a supported eligible arrival:

`score = max(0, 1 - same_ID_interval / benign_fitted_median)`.

A complete window takes the **maximum**, retaining all tied maximum IDs. It is not a reconstruction model or an average-loss detector. The profile requires sufficient support (at least 100 fitting intervals); unsupported, excluded and first observations remain distinct. A true timestamp tie with a predecessor is eligible and scores 1. ROAD's filler ID `0xFFF` is excluded from eligibility but retained in chronology and opportunity accounting.

Bus gaps strictly greater than one second reset predecessor history. Original 64/32 window alignment stays anchored at row zero across gaps. Float-second and integer-tick semantics are separate; the supervisor adapter refuses integer-tick profiles. A 4,096-distinct-ID capture cap spans gaps and fails closed instead of silently evicting history. No eligible arrivals produce **null score and null decision**, not a healthy negative.

Blind spots include timing-preserving payload substitution, absence/suspension mechanisms, legitimate timing drift, unsupported IDs and uncertain public annotations. A CAN ID is not authenticated sender identity. A timing alarm does not establish ECU compromise or dangerous vehicle motion.

### Passive replay engineering

Parent validation/history/windowing → bounded queue → supervised scorer process → outcome/coverage ledger → bounded evidence credits → separate writer process → flushed-line ACKs/artifact commit → external shutdown receipt.

Key files: `can_windowing.py`, `can_supervision.py`, `can_peer.py`, `can_worker.py`, `can_supervised_replay.py`, `can_replay_verify.py`; timing-specific adapter/worker/replay/verifier modules retain the timing contract. Parent observation history precedes dispatch, so queue loss or child restart does not rewrite source history. Labels are joined after scoring.

Every window ends as timely finite, delayed finite, discarded or unavailable. Missing scores are never counted as benign decisions. Healthy ineligible responses are distinguishable from failed processing and do not restart the scorer. Whole-window support and unique eligible-arrival coverage are reported separately. The scorer can have at most one supervised replacement; failed evidence writing prevents operational completion.

This is trusted local process isolation and bounded application queues/records, **not** an OS security sandbox, total native memory bound, hostile-host defense or power-loss durability guarantee. Backpressure can pause a recording reader; it cannot pause a physical CAN bus. No CAN monitor command path controls vehicle actuators.

### CARLA and traffic origin

The repository retains earlier CARLA connection, traffic/spectator, guidance, GUI and collision-measurement tools. They were useful for simulator familiarization and the advisor's broader remote-assistance direction. CARLA control requests are separate from CAN anomaly monitoring. **There is no established CARLA-output-to-CAN-detector bridge or CARLA validation of these CAN results.** Mock CARLA tests are software regressions only.

The evaluated traffic comes from public recorded datasets and constructed fixture/synthetic manipulations, not demonstrated user-collected hardware CAN or virtual-CAN deployments. Some public “recorded” attack releases contain simulated/replaced traffic. No vehicle safety, hardware end-to-end, naval-system or fleet-wide validation has been completed.

## 5. Completed development evidence

Percentages below are study-specific window metrics, generally aggregate across three seeds where applicable. Clean-only FPR is distinct from negative-window FPR within a mixed attack session. See the linked reports for denominators, source assignments and limitations; do not compare unlike populations as one benchmark.

| Study | Saved finding | Evidence and limits |
| --- | --- | --- |
| Car Hacking, five variants × three seeds | Dense recall 39.48%; ID-aware recall 94.42% with mixed test FPR 4.09%. Dense family recall: Fuzzy 99.06%, RPM 59.10%, DoS 0.03%, Gear 0.06%. | [Model comparison](MODEL_COMPARISON_RESULTS.md). About 101.29 seconds normal holdout exposure per seed; not a general below-1% result. |
| ROAD neural replication, 15 fits | Pooled clean FPR: dense 0.83%, sequence 2.50%, ID 13.73%, timing 2.91%, combined 12.83%; dense capture-macro FPR 1.24%. | [ROAD case studies](ROAD_CASE_STUDIES.md), [import](ROAD_DATASET.md). One vehicle, separately fitted; pooled and macro weighting differ. |
| AutoHack C-CAN, 15 fits | 52,451 test windows. ID-aware recall 53.49%, mixed-session negative FPR 0.39%; other recall 32.36–35.71%. Spoofing recall across variants only 3.61–6.21%. | [AutoHack](AUTOHACK_IMPORT.md). Single vehicle/bus and mixed official session; no standalone clean test. Digit-only ID radix assumption unresolved. |
| GEM-CAN | Dense/combined aggregate recall 96.44%, but every model/simple control detected **0/48 isolated tampering windows**. | [GEM results](GEM_CAN_RESULTS.md). DoS overlap drove favorable headline; one selected clean and mixed stationary session, only seven negative mixed windows, novel-ID confounding. |
| Cross-vehicle and three-fold leave-one-vehicle-out | ID variant approached 100% recall **and** 100% target-normal FPR. Timing clean-FPR/recall pairs: Forester 0.25%/19.31%, Traverse 1.07%/14.13%, Silverado 6.85%/4.08%. | [LOSO](CAN_LOSO_COMPARISON.md). 45 fits/15 summaries. Previously inspected public captures; independent sessions not established. DTU paper says Forester attacks were simulated. |
| Post-hoc target-benign onboarding | Reducing target FPR toward 1% substantially reduced recall. | [Onboarding](CAN_ONBOARDING_COMPARISON.md). Exploratory recalibration, not rescued transfer or fresh confirmation. |
| Corrected ROAD per-ID timing | 154/47,537 positive windows detected (0.324%); 2,163/334,938 clean alarms (0.646%); 17/29 episode overlaps. Float/integer implementations changed zero test decisions. | [ROAD timing v2](ROAD_TIMING_V2_RESULTS.md). Filler exclusion/exact chronology did not rescue usefulness. Overlap is not causal target attribution. |
| CAN-MIRGU | 48 captures, 126,663,326 rows, 45 evaluation captures. Timing q99 real-capture recall 78.35%, clean FPR 1.424%; q99.5 77.80%/0.906% with about 922 merged clean false episodes/hour; q99.9 58.53%/0.495%. | [Results](CAN_MIRGU_TIMING_RESULTS.md), [acceptance/correction](CAN_MIRGU_ACCEPTANCE_REVIEW.md). One anonymized vehicle, context/session confounding, exploratory. Density q99.9 FPR 0.077% but real recall 0.344%. |
| Synthetic observability | 33 fixed cases. Heavy 16× extra-arrival manipulation gave six of six event hits; lower rates depended on source/phase. Five effective payload-only cases changed 200 rows each (1,000 total) and left timing outputs unchanged; sixth was a no-op. | [Synthetic mechanisms](CAN_SYNTHETIC_MECHANISMS.md). Constructed perturbations, not physical attacks. Clean 85/12,285 alarms; one prefix exceeded 1%. |
| Payload stable-bit invariants | 39 cases, 30 effective. 16/30 effective cases added attributed frame evidence; 9/30 added any new whole-window alarm, totaling 525 newly flagged windows. Clean FPR rose to 16.02%, 62% and 91.04% across sources despite zero calibration alarms. | [Payload invariants](CAN_PAYLOAD_INVARIANTS.md). Diagnostic only; variable bits invisible and benign drift unacceptable for promotion. |
| Dense supervised replay | 113 acceptance fixtures; 635 parity opportunities. 503 exact returned scores: eight timely, 495 delayed; 132 queue-expired. | [Supervised replay](CAN_SUPERVISED_REPLAY.md). Completion/accounting ≠ full/timely coverage; selected development prefixes. |
| Timing supervised replay and full attack extension | 136 runtime fixtures; first 762 exact windows had no positives. Latest 7,567 exact windows had 16/4,851 positive alarms. | [Timing replay](CAN_TIMING_SUPERVISED_REPLAY.md), [attack extension](CAN_ATTACK_BEARING_REPLAY.md). Engineering parity with poor detection; no independent validation. |

**Claims to avoid:** “under 1% false alarms” without specifying the particular population/cutoff/denominator; “sub-millisecond end-to-end” from dense model-forward arithmetic; “CARLA validated”; “guaranteed zero interference/safety”; “fleet generalization”; “frontier naval defense.” An approximately 0.38 ms dense forward-pass observation excludes parsing, feature extraction, window accumulation, queues, IPC and evidence delivery. Calibration targets do not guarantee held-out FPR.

## 6. Failures, corrections and paths not to repeat

- More inspected-data seeds or architectures cannot fix missing independent provenance. Cross-vehicle novelty was a strong false-alert mechanism; post-hoc onboarding traded away recall.
- ROAD filler/timestamp corrections improved semantics but did not create useful timing recall. Event delay was corrected to use the window's **end** timestamp; misses keep null delays.
- Timing-preserving payload alterations are unobservable to this timing channel. Stable-bit payload rules generalized poorly on clean traffic and remain diagnostic.
- GEM “tampering” aggregate success was confounded by overlapping DoS. Do not present it as isolated tampering detection.
- CAN-MIRGU's first failed run is preserved. Its corrected run omitted the required pre-scoring fixture gate and did not retain an integer detached-launcher exit code. Later 59 acceptance and 11 reporting fixtures do not retroactively repair that protocol. A separate reporting correction retained original score/label/cutoff/headline metrics, correcting condition-specific coverage. Historical calibration score supports and evaluation frame attribution cannot be reconstructed by assertion.
- Power loss interrupted the original LOSO run. Recovery preserved completed work and separately verified recovered exits; an unknown original exit must remain unknown. Earlier partial cross-vehicle runs remain separate from successful retries.
- The original timing integration's unsupported-ID/zero-median verifier edge case was fixed with one extra fixture and a fresh gate/parity run. Earlier artifacts remain preserved; do not rewrite them as if the correction had always existed.
- The HCRL Challenge 2020 metadata intake ended **insufficient evidence**. Archive documentation behind login was not reviewed; vehicle mapping, separate clean sessions, matched context and terms remained unresolved. This is not proof that the dataset is unusable. No importer/archive acquisition was approved by that decision. See [intake decision](CAN_HCRL_INTAKE_DECISION.md).
- Folder/day names, derivatives and repeated clean prefixes are not independent recordings. CAN-MIRGU author-Drive versus UCI byte identity/license and AutoHack release/DOI inconsistencies remain documented unknowns.

## 7. Outstanding work, priority and acceptance

**Next proposed concrete task:** a bounded audit of the **already saved** attack-replay traces, not a new experiment. This is a recommendation based on the completed extension; it has not been implemented or established as a successful mechanism explanation.

| Priority | Task | Acceptance / stopping rule |
| --- | --- | --- |
| 1, useful now | Audit all 16 alarm windows plus a deterministic miss sample fixed before inspecting detailed traces. Reconstruct both same-ID interval endpoints and their labels, all tied score maxima, eligibility, fitted reference, delta and cutoff margin. | Bind to the accepted plan/profile/calibration/source hashes; reconcile all 7,567 windows and 4,851 positives; state exactly which endpoint evidence is available. Produce one supported mechanism statement or explicit uncertainty. No retuning, new capture scoring or invented causal attribution. Any subsequent hypothesis test needs a separately frozen scope. |
| 1, research evidence gate | Qualify authorized independent same-vehicle/bus acquisition groups when available. | Record provenance, lineage, conditions, labels/targets and permitted use; classify qualified/exploratory/insufficient. Freeze the approved q99.5 protocol and assignments before outcomes. Unknown independence stays unknown. |
| 2 | Define researcher triage requirements with the owner. | Explicit recipient, acceptable alert/miss burden, coverage and timing scope. Do not invent budgets or optimize bench deadlines into deployment claims. |
| 2 | Improve continuation portability and evidence access using saved material and fixtures. | Fresh clone runs fixtures; dependencies and local-only paths are documented; historical hashes/version guards remain enforced. Authorized local-data reruns use new outputs and valid parity/export rather than patched manifests. |
| 3 | Fix the known research-workspace GUI admission mismatch if requested. | `can_data.py` accepts `can_train_test`; the workspace GUI validator still refuses it. Align the GUI with the importer and add a fixture without changing dataset split/label semantics. CLI preparation is the existing workaround. |
| Deferred | New models, source-specific payload/absence channels, live-CAN adapter or CARLA integration. | Only after a defined mechanism, evaluation source and requirement justify the change. None is authorized as the immediate handoff task. |

### Recording access and week-long gap

The owner does not have new recordings and has an advisor request pending. The owner will handle contact; the assistant should not write/send another reminder or interpret silence as approval to obtain restricted data.

If the professor does not respond for a week, useful work remains: saved-trace endpoint attribution, fixed protocol/intake tables, fixture regressions, evidence portability and a requirements discussion. Finish those bounded deliverables and report any actual blocker. Avoid an indefinite training/optimization loop. If only independently documented **clean** recordings arrive, a separately frozen clean false-alert/coverage study is possible; attack recall remains unmeasured. CARLA recordings do not fill the CAN acquisition gap.

## 8. Setup, checks and reproduction

### Fresh clone and fixture checks

Authenticated access to the private repository is required. A Windows Python 3.12 CPU environment with NumPy, PyTorch and importable tkinter is sufficient for these tests; no CARLA server or GPU is required. Dependencies are range specifications, not a portable exact lock. The existing local CPU runtime is Python 3.12.6 / NumPy 2.5.3 / PyTorch 2.14.0+cpu; it shares other dependencies through a `.pth` reference to `.venv`. Historical bundle loaders enforce their saved actual versions and source hashes.

```powershell
git clone --config core.autocrlf=false --branch handoff/can-security-2026-10-03 https://github.com/pjmitchell7/cav-security-lab.git
cd cav-security-lab
py -3.12 -m venv .venv-handoff
$py = '.\.venv-handoff\Scripts\python.exe'
& $py -m pip install -r requirements-can.txt
$env:PYTHONDONTWRITEBYTECODE = '1'
& $py -B -m unittest discover -s tests -p 'test_*.py' -v
& $py -B -m scripts.check_can_timing_replay_acceptance --out runs\reports\handoff-timing-NEW
& $py -B -m scripts.check_supervised_can_acceptance --out runs\reports\handoff-supervisor-NEW
& $py -B -m scripts.check_can_mirgu_acceptance --out runs\reports\handoff-mirgu-NEW\acceptance.json
& $py -B -m unittest tests.test_can_attack_replay -v
```

Run gates sequentially and stop on nonzero exit; do not reuse receipts. Different installed versions may pass fixtures without accepting historical model bundles. This handoff ran **376 full-discovery fixtures**, **136 focused timing checks**, and **113 focused supervisor checks**, all with zero failures/errors/skips. These suites overlap and counts must not be added as independent evidence. The full suite includes the attack and CAN-MIRGU fixtures. Saved attack replay was verified read only. Raw logs and full test transcripts remain local; the published evidence index records aggregate receipts/hashes.

### Verify existing saved replay without a new experiment

From the original local project, which contains the ignored outputs:

```powershell
$py = '.\.venv-can-replay-cpu\Scripts\python.exe'
& $py -B -c "from cavlab.can_timing_replay_verify import verify_timing_artifacts; print(verify_timing_artifacts('runs/replay/road-attack-supervised-v1-20261003','runs/replay/road-attack-supervised-v1-20261003.launcher.json'))"
```

### Recorded reproduction recipe, not executed for this handoff

The following requires authorized local prepared ROAD data, the historical timing profile/calibration and matching runtime gate. It reproduces the **development engineering check**, not independent validation. Always use fresh output paths. The plan binds absolute source paths and hashes; a new laptop needs explicit authorized data preparation and provenance/parity, not silent manifest rewriting.

```powershell
$py = '.\.venv-can-replay-cpu\Scripts\python.exe'
$report = 'runs\reports\can-attack-replay-NEW'
$plan = 'runs\bundles\road-attack-replay-NEW\capture-plan.json'
$replay = 'runs\replay\road-attack-supervised-NEW'
$profile = 'runs\bundles\road-timing-supervised-v1-20260930\profile.json'
$calibration = 'runs\bundles\road-timing-supervised-v1-20260930\calibration.json'
$gate = "$report\regression-gate"
& $py -B -m unittest tests.test_can_attack_replay -v
& $py -B -m scripts.check_can_attack_replay freeze --out $plan
& $py -B -m scripts.check_can_timing_replay_acceptance --out $gate
& $py -B -m scripts.check_can_timing_replay_parity --plan $plan --profile $profile --gate $gate --out "$report\native-parity.json"
& $py -B -m scripts.run_supervised_can_timing_replay --timeout-s 600 --plan $plan --profile $profile --calibration $calibration --out $replay
& $py -B -m scripts.check_can_timing_replay_parity --plan $plan --profile $profile --gate $gate --replay $replay --launcher "$replay.launcher.json" --out "$report\supervised-parity.json"
& $py -B -m scripts.check_can_attack_replay audit --plan $plan --replay $replay --launcher "$replay.launcher.json" --parity "$report\supervised-parity.json" --out "$report\acceptance.json"
```

Earlier study/import/summary commands and dataset-specific assumptions remain in their linked result/protocol documents and `examples/`. They require local data. In particular, [the supervised dense recipe](CAN_SUPERVISED_REPLAY.md#run-and-inspect) requires the saved version/hash-bound bundle; [CAN-MIRGU's protocol](CAN_MIRGU_EVALUATION_PROTOCOL.md) cannot resume historical runs under changed evaluator code. Do not launch them merely to refresh this handoff or to fill missing historical numbers.

## 9. Local-only paths, provenance, hashes and exclusions

All paths below are relative to **`C:\Users\mitch\Documents\cav-security-lab`**. GitHub contains the implementation and sanitized summaries, **not** these artifacts. Existing Markdown links into `../runs/` deliberately refer to the original local checkout and will not resolve on GitHub.

| Local-only location | Contents / role |
| --- | --- |
| `data/raw/` and other local acquisition directories | Public-release captures from Car Hacking, ROAD, AutoHack, GEM, DTU and author-Drive CAN-MIRGU. Actual bytes and use/redistribution terms are source-specific; public access alone grants no redistribution permission. |
| `data/processed/car_hacking`, `road-capture-v1`, `autohack-c-can-window-mask-v1`, `gem-can-v3`, `can-train-test-set01-multi-vehicle-v1` | Prepared row arrays, labels, metadata and split artifacts. Earlier `autohack-c-can-v1`, `gem-can-v1`, cross-vehicle/Silverado-clean variants also remain local. |
| `data/manifests/can-mirgu-author-drive-20260930.json`, `can-mirgu-protocol-evidence-20260930.json` | Local acquisition/source-assignment evidence, not capture distributions. Omitted from this publication. |
| `runs/can/road-comparison-20260923`, `autohack-c-can-window-mask-v1-20260924`, `gem-can-v3-comparison-20260924` | Neural study weights/scores/ledgers; AutoHack family report is inside its study root. |
| `runs/can/can-train-test-set01-loso-v1-20260925` | Three-fold study, recovery ledgers and source snapshots. Earlier cross-vehicle partial and retry roots remain separate. |
| `runs/can/can-mirgu-timing-v1-20260930` and `...-fixed1` | Preserved failed first run and corrected exploratory evaluation. Reporting correction/frozen evaluator are separate under `runs/reports/`. |
| `runs/reports/road-per-id-timing-v2-20260929-final`, `can-train-test-set01-loso-v1-20260925`, `road-capture-comparison-20260924-verified` | Saved analysis summaries/artifacts. Synthetic/payload artifact paths are documented in their reports. |
| `runs/bundles/dense42-supervised-20260930` | Version/hash/parity-bound dense bundle, including model weights; not published. |
| `runs/bundles/road-timing-supervised-v1-20260930` | Timing profile, calibration and original prefix plan. |
| `runs/bundles/road-attack-replay-v1-20261003/capture-plan.json` | Frozen six-capture plan: three clean prefixes and three full attack captures. |
| `runs/replay/road-attack-supervised-v1-20261003`, sibling `.launcher.json` | Saved window/row evidence, summary, checksums, completion and external exits. |
| `runs/reports/can-attack-replay-v1-20261003` | Eight-fixture receipt, native/supervised parity, independent label/decision audit, final 136-check gate and handoff receipt. |
| `.venv`, `.venv-road-gpu`, `.venv-can-replay-cpu` | Local runtimes; not redistributed. |

Selected SHA-256 identities verified from local files; the evidence index contains further aggregate receipt/source identities and capture hashes recorded by the frozen plan:

| Artifact | SHA-256 |
| --- | --- |
| Attack capture plan | `d7da8bf0f8bdb4362a1c61cafbf667b7a442fe9961bca7352ceadad35310e03a` |
| Timing profile | `af458a48661d2541eccbf053a0087f5684a63e1b410b5da3eed95bfc7c719794` |
| Timing calibration | `02a617ae32ad52f22a9338a748967465f7691244e3d0dbfd3e4a3929b215a458` |
| Attack acceptance JSON | `3ab70fcff0103d0124a5a023d459e60d943976ef5e2eeb73a160c1036246b803` |
| Attack checker source | `e97b11bd0b82649ee250e6d5fdaa7a93dd5c67eb173d36e26d0a9d3647d6ff1e` |
| Attack fixture source | `93234552b62c7a97a91c9d34d65f7a8c74170e3c755bfd0f16b74f91d3364014` |
| Dense supervised bundle manifest | `183d7620e4345de43bb0f2527970125a5843bcb48c13a00601e6fd6f14aef253` |

Raw source and prepared-array hashes copied from a frozen plan are **recorded provenance**, not a fresh independent reread/hash of every large dataset during this handoff. Artifact identity is not proof of annotation truth, physical authenticity, independence or legal permission. Do not silently rebuild a historical bundle or relax source/version/parity checks when transferring machines.

Intentionally excluded: credentials/tokens/keys/cookies/`.env`; personal correspondence including `docs/CAN_RECORDING_REQUEST.md`; all raw/prepared data, restricted or uncertain-license captures, weights, score archives, row-level trace logs and entire `runs/`; environments, `.codeboarding` caches, full chat dumps and unrelated files. The GitHub branch cannot reproduce recorded studies without separately authorized local data/model artifacts. It can run the fixture suite immediately.

## 10. Attribution, evidence quality and unknowns

The owner set the purpose and priorities, requested manual simulator manipulation and measurable collision details, corrected misunderstandings, asked for candid multi-agent review and a higher-level reassessment, authorized the research narrowing and engineering work, and prioritized honest interview/advisor explanations. Implementation, tests, analyses and document drafting were substantially AI-assisted. Do not claim the owner personally wrote every line. Inherited class-project ideas/code references, public data and upstream libraries are distinct from current implementation work. File timestamps/commit metadata do not establish individual authorship.

The workflow used parallel review agents for research decisions, code boundaries and publication checks, followed by evidence reconciliation and fixture gates. Those are agentic verification/review loops, not sentient collaborators, independent empirical validation or security certification. The publication review found no specific embedded-credential/raw-capture blocker in the reviewed snapshot; it is not a comprehensive legal or security audit.

Three evidence levels must stay separate:

1. **Development research:** exposed recorded data and constructed perturbations; measured tradeoffs and weaknesses with disclosed protocol limits.
2. **Engineering parity:** matching historical/native detector behavior under bounded supervision, plus loss/deadline/writer accountability and invented fault checks.
3. **Independent validation:** still missing documented fresh matched acquisition groups for the declared mechanism. Neither of the first two supplies it.

Unavailable or unresolved: complete earlier assistant reasoning/tool history across all chats; unshared advisor responses or lab inventory; independent acquisition mapping for several public releases; some license/byte-identity issues; deployment alert/miss/deadline requirements; true hardware collection-to-alert latency; causal explanation for the latest alarm maxima; and physical CAN/CARLA/naval-system integration. The available conversation contains many user decisions and partial assistant transcripts, not a complete execution diary. Current code, dated reports and saved receipts take precedence over unsupported recollections, while missing evidence stays missing.

The next assistant should continue from the ranked tasks above, preserving this distinction and the actual approved question. A supported negative result is useful completion of a bounded research question; it is not a reason to keep tuning until the benchmark looks favorable.
