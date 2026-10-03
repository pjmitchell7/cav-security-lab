# Next CAN research decision: useful detection across recordings

Recorded 2026-09-30, America/New_York. Source repository: `pjmitchell7/cav-security-lab`; local HEAD `6431985eb43f03727ae0ca7bfe8df2c85b8c4693`, with substantial existing uncommitted work. This document records a plan and source review. No new detector experiment, training, capture download, or test execution occurred in this planning pass.

## Purpose and position

The broader goal is a CAN security system that recognizes suspicious vehicle messages and supplies trustworthy evidence for a defensive decision. The thesis compares message identity, timing, and temporal context in benign-only detection. The current implementation evaluates recorded traffic offline. Dependable live protection and an actuator-response policy remain future work.

The completed studies exposed a recurring problem: a detector can recognize unfamiliar vehicle traffic while missing attacks or producing an excessive alert burden. More training on the same evidence does not establish that this problem is solved. The supervised replay adds accountable delivery, including lost and delayed scores; it does not improve classification by itself.

The next milestone narrows the research question to one enrolled vehicle/bus and one observable mechanism. This reduces confounding and gives the next experiment a decision that ends it. It does not establish a general autonomous-driving defense system.

## Question, recipient, and limits

**Question:** after enrollment on normal traffic from one identified vehicle and bus, can an early-arrival detector identify unexpected extra messages in separate recordings under comparable benign conditions?

The immediate recipient is a researcher reviewing recorded traces. The output is passive triage evidence. An acceptable operational alert burden, response deadline, and missed-event budget have not been established. A calibration quantile is an experimental operating point, not a deployment requirement.

The current rule observes message timing. Timing-preserving payload substitution and missing-message attacks require different observations and are explicit blind spots. CAN-ID attribution must be checked separately from an alert that merely overlaps an attack interval. Vehicle motion, collision physics, and remote-guidance behavior are not measured by this experiment.

## Why these choices

| Choice | Reason |
| --- | --- |
| Enroll one vehicle/bus | Different vehicles use different identifiers and normal patterns. Start by measuring recording-to-recording variation within a known enrollment scope. |
| Keep entire acquisition groups in one partition | Overlapping windows, excerpts, and derivatives of one recording cannot serve as independent confirmation. |
| Fit on benign traffic; calibrate separately before evaluation | Learn a normal reference and choose fixed cutoffs without using final attack outcomes to make the result look better. Benign data can still be incomplete or contaminated. |
| Start with interpretable rules | Test a causal timing hypothesis before investing in another architecture/seed sweep. This does not rule out later payload or sequence models. |
| Require comparable clean collection context | A difference between road driving and a stationary attack test can resemble attack discrimination. |
| Report delivery and detection separately | An accurate score that never arrives is a lost opportunity; a reliable process can still return an inaccurate score. |

## Source review: what is actually fresh?

The metadata-only local audit found no documented untouched source ready for this confirmation. It inspected documentation, manifests, paths, and archive metadata, without reading new candidate frame values or scoring outcomes. Exposure in other chats or external tools is not fully available; absence of a local run is not proof of global freshness.

| Local collection | Evidence and disposition |
| --- | --- |
| Car Hacking | Baselines, label/time audit, model comparisons, and replay already exposed the selected captures. See [capture audit](CAPTURE_AUDIT.md). |
| ROAD | The 12 ambient and 29 compatible attack captures were evaluated. Four excluded accelerator scenarios lack the frame/target annotations needed for this test. See [ROAD import](ROAD_DATASET.md). |
| AutoHack | C-CAN was evaluated. P-CAN is detector-unscored here but shares examined acquisition context and had importer-level label/count inspection. It could support exploratory replication, not untouched independent-session confirmation. See [AutoHack import](AUTOHACK_IMPORT.md) and [prior source decision](CAN_NEXT_EXPERIMENT.md). |
| GEM-CAN | The selected clean and mixed stationary-attack recordings were evaluated. See [GEM import](GEM_CAN_IMPORT.md). |
| DTU can-train-and-test | Selected files already span source sets 01, 02, 03, and 04. Additional set names do not establish new vehicles or independent drives. Exact overlap for every unacquired file remains unchecked. See [source methods](CAN_TRAIN_AND_TEST.md), [LOSO limits](CAN_LOSO_COMPARISON.md), and `examples/can_train_test_set01_multi_vehicle_manifest.json`. |
| CAN-MIRGU | All 48 acquired captures are exposed. Day folders are provisional groups; session independence and comparable clean/attack context remain unresolved. See [intake](CAN_MIRGU_INTAKE_RESULTS.md) and [timing results](CAN_MIRGU_TIMING_RESULTS.md). |

**DTU provenance clarification:** the published paper states that all Forester attacks were simulated; DoS, fuzzing, systematic, and interval attacks used replay/injection; some labeled spoofing/standstill captures were simulated replacements. Its unlabeled collection retained corresponding live captures. These revision-specific details are in [the published version, section 4.4, printed page 18](https://backend.orbit.dtu.dk/ws/files/354413940/1-s2.0-S0167404824000786-main.pdf). Existing score arithmetic is unchanged. Physical-attack fidelity needs capture-level evidence; “recorded CAN” alone does not establish live attacks on the named vehicle.

### Bounded next intake

First inspect the release metadata for **HCRL Car Hacking: Attack & Defense Challenge 2020**, DOI [10.21227/qvr7-n418](https://doi.org/10.21227/qvr7-n418). This is a conditional candidate, not a qualified holdout. The [collector page](https://ocslab.hksecurity.net/Datasets/carchallenge2020) describes Hyundai Avante CN7 traffic, preliminary stationary/driving recordings, stationary final traffic, and timestamp/ID/DLC/payload/class/subclass fields. Separate clean-only fit, calibration, and confirmation sessions, usable clean duration, physical-vehicle aliases, lineage, overlap, and release terms still need verification.

The [competition paper](https://www.ndss-symposium.org/wp-content/uploads/autosec2021_23035_paper.pdf) describes a competition submission schema differing from the currently advertised labeled release and mentions two cars during preliminary/final testing. Check the actual release schema and physical-vehicle mapping; do not assume that a shared model name means one vehicle. The IEEE landing page could not be fetched by the web tool because of its robots policy. That is not evidence that user download access is unavailable. No archive was downloaded in this pass.

The author-maintained [TTIDS collection](https://github.com/EmbbededSecurity/AutomotiveSecurity/tree/main/Dataset) is a secondary lead. Its visible collection and paper do not yet resolve driving-clean availability, vehicle/session mapping, matched collection context, or data-use terms. Do not substitute it automatically if the first candidate fails. Older local collections remain development evidence.

Bound the HCRL intake to one pass through release metadata, its paper/README, and any available archive listing, followed by at most two focused checks for named missing facts. If independent acquisition groups or comparable clean/attack context still cannot be established, end with insufficient evidence. Stop before building an importer or exhaustively auditing raw-file overlap when essential provenance already fails. Investigating another source is a separate recorded decision, rather than an automatic continuation of this intake.

## Qualification gate

Before selecting files, record the following with evidence or an explicit unknown:

- Release identity, source URL, acquisition date, hashes when acquired, permitted use, and redistribution status. Public availability is not a redistribution license.
- Physical-vehicle alias and bus/channel; fit, calibration, and evaluation records must refer to the same enrollment scope.
- Separate acquisition sessions, parent/derivative groups, excerpts, repeated prefixes, prior inspection, and exact/partial overlap. Distinct names or rebased clocks are insufficient.
- Clean operating conditions and attack operating conditions. Negative rows within a mixed attack recording do not replace standalone clean recordings.
- Timestamp unit/origin, ordering and reset/gap policy, frame schema, annotations, attack target IDs, and real versus simulated acquisition.

A proposed confirmation needs separate clean fit and calibration acquisition groups, separate clean evaluation groups covering ordinary variation, and annotated attack evaluation with comparable clean context. Plan for at least two clean evaluation sessions to expose some variation; this is a design floor, not proof of statistical sufficiency. Report actual independent session counts and exposure. If required relationships remain unknown, label the source exploratory or insufficient; do not invent unique session IDs.

Use the existing [inventory contract](CAN_NEXT_MILESTONE.md) for declarations and structural checks. Readiness from that checker does not independently prove a source claim true. Keep final score outcomes reserved while checking schema, chronology, lineage, and label alignment.

## Small comparison to freeze after qualification

1. Use the existing per-ID early-arrival rule, whole-bus density comparator, and always-alert/never-alert controls. Freeze source-specific preprocessing, eligibility, gap resets, 64-frame/32-hop windows, capture weighting, event definitions, code/dependency hashes, and source assignments before fitting. Do not transfer ROAD-specific identifier exclusions.
2. Use the existing q99/q99.5/q99.9 calibration grid, higher-quantile cutoffs, and strict `score > cutoff` decisions. Save thresholds before joining evaluation labels. Report every operating point; selecting one after final outcomes makes subsequent claims exploratory.
3. Run the existing relevant fixture acceptance gate before any real-capture scoring. Save original row identities and separate label sidecars. No new neural-model training or random-seed sweep is proposed.
4. Report per-session/capture results and pooled numerators/denominators: clean-window FPR, connected alert episodes/hour, occupied support time, unscored coverage, unconditional attack-window/event recall, recorded-clock event delay with misses, and target-ID attribution. Keep background false positives inside attack files separate from standalone clean false positives. Episodes and occupancy are retrospective, not delivered operator notifications.
5. Reconcile source, artifact, and row counts/hashes and disclose exclusions and partial results. Overlapping windows and multiple seeds do not create independent sessions. Any statistical uncertainty must respect acquisition groups; insufficient groups stay insufficient.

Timing integration into the supervisor is a separate engineering task. Its current source adapter and dense bundle cover prepared Car Hacking. Offline timing evidence must qualify first; later delivery work needs its own adapter, parity, deadlines, and acceptance contract. No automatic actuator response is authorized by this research result.

## Stop and next decision

End the source intake with one explicit decision: **qualified for the declared scope**, **exploratory only**, or **insufficient evidence**. List missing evidence rather than repeatedly searching for a more flattering benchmark. If qualification fails, prepare a focused acquisition request for existing recordings and their metadata; this does not require CARLA or a GPU. Sending a request to another person is a separate action.

A declared synthetic mechanism study on exposed clean traces is a bounded development alternative: extra-message perturbations versus timing-preserving payload substitution can test observability. It would not provide fresh physical-attack confirmation and must be labeled accordingly.

End an actual qualified comparison with evidence supporting, rejecting, or insufficient to assess the narrow mechanism claim. Operational usefulness remains undecided until a recipient's alert and miss budgets are specified. A negative result completes this milestone. New tuning requires a new hypothesis, declared development data, and later fresh confirmation.

### Predeclared research decision

This first comparison seeks a reproducible timing signal in the qualified recordings. Its primary point is per-ID timing at q99.5, chosen as the middle of the existing grid before inspecting candidate scores. Other cutoffs and the density comparator are secondary results; they cannot rescue a failed primary claim by post-hoc selection.

Require at least two predeclared independent attack acquisition groups with matched clean controls and unambiguous injected target IDs. For each group, measure the fraction of all target-positive windows that trigger the annotated ID, including unscored windows as missed opportunities. Clean controls use all windows containing that ID as their opportunity denominator. Freeze the matching policy and all group assignments before scores. A timing alarm on an unrelated ID is not a target-attributed hit.

Missing scores must not improve the primary comparison. Let H be target-attributed attack hits, A all target-positive opportunities, U_A unavailable attack scores, F target-attributed clean false alerts, N all clean opportunities containing the target ID, and U_N unavailable clean scores. The attack bounds are H/A through (H+U_A)/A; clean bounds are F/N through (F+U_N)/N. These upper bounds represent uncertainty, not additional observed hits or false alarms. Keep the actual unconditional attack recall, scored-clean FPR, and unavailable counts distinct. Zero opportunity denominators cannot support this comparison.

- **Descriptive signal support:** the attack lower bound exceeds the clean upper bound in every predeclared matched group, with target-attributed hits in at least two independent groups. Report each bound and sample size; a small difference does not establish utility or statistical significance.
- **Primary criterion fails:** the attack upper bound is no greater than the clean lower bound in any predeclared group, or complete scoring yields no target attribution in a required group. Report the failed conditions. This rejects the declared repeatability criterion on those recordings, not the possibility of all future timing detectors.
- **Insufficient evidence:** unresolved lineage, matching, target annotations, alignment, fewer than two independent groups, zero denominators, or bounds overlapping because of unavailable scores prevent the defined decision. A detector's unsupported target IDs remain coverage failures and missed opportunities; they must not be removed to make the criterion pass.

Neither descriptive support nor a favorable secondary point establishes acceptable researcher triage. That later claim requires explicit review and miss budgets. Dependence within overlapping windows prevents interpreting their count as an independent sample size.

## Review and present status

Three separate review tasks examined the research decision, local exposure, and public-source evidence. Findings were checked against local documents and primary sources. The research reviewer received prior results, so this was independent critique with a partially informed perspective, not a blind assessment or security certification.

**Intake decision completed 2026-09-30:** the bounded [HCRL release review](CAN_HCRL_INTAKE_DECISION.md) ended with insufficient evidence for the declared independent recording scope. The publisher metadata was accessible; the archive requires login and its internal README/manifest was not reviewed. Vehicle mapping, separate clean sessions, and matched controls remain unverified. Archive documentation could resolve some unknowns, so this is not proof that suitable recordings are absent.

**Current acquisition action:** the owner confirmed no recordings are available and requested the [advisor draft](ASSISTANT_HANDOFF.md#recording-access-and-week-long-gap). Seek existing authorized CAN logs and collection history. The draft is unsent. No source is yet qualified and no GPU is required for this acquisition decision.

**Separate development study completed 2026-09-30:** the approved [synthetic mechanism check](CAN_SYNTHETIC_MECHANISMS.md) ran 33 predetermined cases on three exposed ROAD prefixes. It reused frozen historical q99 timing/density cutoffs rather than this future plan's q99.5 primary cutoff. Added-message attribution was sensitive to rate, phase and source condition; actual payload substitutions produced identical timing results. This clarifies the rule's coverage without qualifying independent recordings or satisfying this plan's repeatability criteria. No training, retuning, live CAN or CARLA evaluation was performed.

## Payload diagnostic decision completed (2026-09-30)

The separate [payload invariant check](CAN_PAYLOAD_INVARIANTS.md) completed 39 predetermined development cases on the same exposed ROAD preparation. It learned fixed bits per exact CAN-ID/DLC group, calibrated on separate benign recordings before evaluation, and retained unavailable coverage reasons. The fixture gate passed 25 checks; an independent informed reviewer reconciled saved mutations, scores, attribution, source counts and hashes.

Sixteen of 30 effective edited cases gained new attributed frame evidence, while only nine created a new whole-window alarm. Changes to varying bits remained invisible. Zero calibration alarms coexisted with 16.02%, 62.00% and 91.04% clean-window FPR across the three prefixes. This rejects promotion of this simple invariant rule into broadly useful alerting on these development recordings. It does not qualify independent acquisition groups or satisfy this plan's timing criterion.

The completed negative result strengthens the need for representative benign enrollment, calibration and evaluation conditions. Keep the invariant scorer as an interpretable diagnostic baseline. Authorized signal definitions could inform a separately specified semantic check, but inferred byte masks cannot establish valid commands or sender authenticity. Continue the existing recording request; further architecture or cutoff tuning is not the next evidence gate.


## Continuation note, 2026-10-03

This document records its original dated decision or implementation state. The [assistant handoff](ASSISTANT_HANDOFF.md) reconciles the current status: supervised timing integration and the additive attack-bearing engineering check are complete; independent recording qualification remains open. The owner manages advisor correspondence. The omitted email draft is personal correspondence, not a published protocol.
