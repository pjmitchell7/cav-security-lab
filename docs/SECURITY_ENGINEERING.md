# Security engineering and evidence plan

This project studies benign-only CAN anomaly detection. The [frozen five-model comparison](CAN_PROTOCOL.md) and [dense baseline](BASELINE_30_EPOCH.md) supply offline research evidence. The separate passive monitor, local inference bundle, and replay workflow have source-review evidence and a [completed recorded-frame experiment](MONITOR_REPLAY_RESULTS.md) as of September 23, 2026. Fault-path and regression testing remain unperformed. This work does not change the frozen comparison or establish vehicle safety, security certification, or deployment readiness.

## Scope and assumptions

The current input is recorded classical CAN data, with up to eight payload bytes. Capture timestamps and labels describe the recording; they are not independently authenticated observations. The model sees payload, DLC, a vocabulary representation of CAN ID, and, for specified variants, interarrival timing. It does not observe all vehicle state, establish physical signal correctness, or identify the originating ECU.

Classical CAN alone does not authenticate senders. An arbitration ID can be associated with an ECU in a particular vehicle configuration, but a matching ID is not authenticated ECU identity: another sender can use it. An unseen ID means absence from the training vocabulary; legitimate configuration changes and unfamiliar operating states can also produce novelty. Neither a familiar ID nor a low anomaly score proves that a frame is safe. The primary [can-train-and-test paper, §§2.1–2.3](https://arxiv.org/html/2308.04972v1) describes arbitration, absent authentication, and spoofed traffic.

The working threat assumptions cover untrusted recorded frames, misleading or malformed metadata, flooding-like load, missing observations, and modification of local model or preprocessing artifacts. They do not establish coverage of all attacks. Ethernet switching, remote-access security, physical bus faults, compromised sensor truth, and fleet-wide behavior require their own system specification and evidence. A CAN experiment cannot by itself substantiate a general Layer 2 network-defense claim.

## Intended monitor boundary

```text
Recorded input -> validation -> fixed preprocessing and model -> anomaly events
                       |                    |                         |
                       +---------- health and audit evidence --------+

Vehicle safety controller: separate responsibility; no actuation path from this monitor
```

The monitor emits observations and health status. Its contract distinguishes an anomaly from invalid input, incomplete windows, stale input, scorer failure, and lost coverage; it must not interpret failure to score as normal traffic. Local replay demonstrates behavior for the recorded inputs exercised; it does not recreate electrical arbitration or prove all contract branches or real-time operation.

Source inspection shows separate `model_alarm`, monitor health, and unfamiliar-ID coverage fields, bounded frame and ID history, and distinct recorded timestamps and observer-freshness clocks. The completed replay scored 997,775 frames into 31,175 windows, attaching labels only afterward. It exercised coverage warnings and ordinary inference; zero fault/reset/staleness counters do not validate those unexercised branches. There is no live CAN driver, actuator interface, autonomous transmission, or implemented queue/backpressure monitor in this scope.

A future vehicle integration would need verified resource isolation, trusted observation paths, and a vehicle-state-aware response design. An anomaly score must not directly command braking or steering. Blocking traffic can itself disrupt a safety function. NHTSA G.17 calls for a response appropriate to the identified risk, while T.15–T.16 address isolation and gateway boundary controls; the passive boundary here is a project design decision informed by that guidance. See [NHTSA, §§4.2.8 and 8.7.2](https://www.nhtsa.gov/sites/nhtsa.gov/files/2022-09/cybersecurity-best-practices-safety-modern-vehicles-2022-tag.pdf).

Implementation details are in [CAN_MONITOR.md](CAN_MONITOR.md) and [CAN_REPLAY.md](CAN_REPLAY.md). [MONITOR_REPLAY_RESULTS.md](MONITOR_REPLAY_RESULTS.md) distinguishes the actual experiment from unperformed validation.

## Requirements and evidence

**Measured** means a result exists for the stated experiment and population. **Implemented — unverified** means code exists, but the broader assurance requirement has not been demonstrated. **In progress — unverified** means implementation is underway. **Planned** means evidence or design work remains. None of these labels implies independent assurance.

| Requirement | Present evidence and status | Evidence needed to close the gap |
| --- | --- | --- |
| Define protected functions, attacker access, operating conditions, and consequences of both missed and false alerts. | **Planned.** The offline research scope is documented; a target vehicle/network specification and hazard analysis are absent. | Trace each relevant hazard to a requirement, mitigation, verification method, and accountable reviewer. Derive numerical acceptance limits from this analysis. NHTSA G.4–G.8 support risk assessment and layered protection. |
| Preserve training/calibration/test separation and source identity. | **Measured** for the recorded dense runs; **implemented — unverified** for broader assurance of every supported input. Training-only preprocessing, chronological splits before windowing, frozen calibration, and hashes are described in [protocol](CAN_PROTOCOL.md) and [data format](DATA_FORMAT.md). | Independent review of label provenance, capture overlap, preprocessing, and saved-score reproduction. Exact duplicate checks do not establish that distinct captures contain no shared excerpts. |
| Bind the model, vocabulary, scaler, threshold, feature order, and provenance into one consistent inference configuration. | **Measured:** bundle load and replay with matching prepared-input hashes completed. **Implemented — unverified** rejection branches: [bundle source](../cavlab/can_bundle.py) checks schema, hashes, saved threshold, and finite CPU weights. | Demonstrate rejection of mismatches, missing/corrupt artifacts, unsupported versions, and nonfinite results, plus scoring parity. Hash agreement proves consistency with a reference, not the authenticity of a reference that an attacker can also replace. |
| Detect relevant attacks with acceptable false-alert cost. | **Measured:** dense recall is 0.0302% for DoS, 99.0592% for Fuzzy, 0.0644% for Gear, and 59.0981% for RPM, averaged across three seeds on one split. [One sequence GRU run](SEQUENCE_FIRST_RUN.md) is also recorded; 11 principal runs remain outstanding. | Complete the predeclared GRU comparison; add independently collected benign drives and a separately prepared ROAD study. Preserve a new final holdout if later development uses inspected test results. |
| Meet observation-to-alert deadlines while preserving coverage under load. | **Measured:** baseline model-only timing and capture-time delay; recorded replay observer/callback timing with a high-resolution clock. All 31,175 callbacks were below the 50 ms bench budget. No end-to-end deadline is established. | Measure input acquisition, parsing, buffering, scoring, and delivery on the intended hardware. Include queue age, dropped frames, window coverage, memory/CPU use, overload behavior, recovery, and missed episodes. The synchronous callback cannot be preempted. |
| Keep monitor faults and alerts from creating unsafe control behavior. | **Measured:** passive recorded inference and unknown-ID coverage warnings. **Implemented — unverified:** fault/reset/staleness handling. **Planned:** vehicle integration assurance. | Exercise failure branches and demonstrate resource limits, degraded health, bounded failure handling, and separation from actuation. Any future control response requires separate hazard-based validation; a passive process alone does not prove hardware isolation. |
| Keep the evidence reviewable as software and data change. | **Implemented — unverified:** run/source/data identities and completion records; **planned:** independent security review and maintenance process. | Maintain dependency inventory, vulnerability dispositions, requirement-to-evidence links, release/recovery records, and independent review. NHTSA G.12–G.15 and G.19–G.21 support these practices. |

The NHTSA references above identify [voluntary automotive guidance](https://www.nhtsa.gov/sites/nhtsa.gov/files/2022-09/cybersecurity-best-practices-safety-modern-vehicles-2022-tag.pdf), not a certification achieved by this repository. [NIST SSDF](https://csrc.nist.gov/pubs/sp/800/218/final) informs software vulnerability prevention and remediation; [NIST SP 800-160 Vol. 2 Rev. 1](https://csrc.nist.gov/pubs/sp/800/160/v2/r1/final) informs the need to withstand disruption and recover. Specific mechanisms in this table are proposed project requirements.

## Error, time, and availability have separate meanings

| Quantity | What must be reported | Current limitation |
| --- | --- | --- |
| False-positive rate | `FP / (FP + TN)`, with the exact benign population and counts. | The 99th-percentile calibration rule targets nominal 1% calibration FPR. It guarantees neither a holdout rate nor a 1% total error rate. |
| False-negative rate | `FN / (TP + FN)` by attack family, plus missed/detected episodes. | High precision does not compensate for missed attacks. Dense DoS and Gear window recall is near zero. |
| False-alert burden | Merged false-alert episodes, benign exposure, and estimated rate; operational review/intervention cost remains separate. | Each seed reuses 101.289655 seconds of benign holdout. It contains 21–23 false-alert episodes; extrapolated hourly rates do not establish long-drive behavior. |
| Detection deadline | Fraction of all attack episodes detected within a justified time limit, together with misses and end-to-end delay. | Current delay statistics exclude undetected episodes and use capture timestamps. No justified deployment deadline has been specified. |
| Availability and coverage | Input loss, stale data, scorer downtime, queue age, and proportion of observations/windows processed. | A score is unavailable until a complete 64-frame window exists; subsequent windows advance 32 frames. Frame counts impose no fixed elapsed-time bound. Silence cannot complete a window. |

The dense baseline's mean batch-one forward median is **0.3794 ms**, with mean forward p95 **0.4378 ms**, in the recorded CPU environment. Those measurements exclude parsing, buffering, feature construction, and alert delivery. They are not a response-time guarantee. See the complete populations and methods in [BASELINE_30_EPOCH.md](BASELINE_30_EPOCH.md).

The separate replay observed per-capture scorer callback medians of **0.7193–0.7564 ms**, including feature construction and score validation. No observed callback exceeded the 50 ms bench setting; it is not a justified safety deadline or a guaranteed bound. The earlier coarse-clock replay cannot support latency claims. See [replay measurements and exclusions](MONITOR_REPLAY_RESULTS.md).

Acceptance criteria must specify the operating conditions, uncertainty, and relative consequences of each failure type. The [NIST AI RMF, §3.1](https://airc.nist.gov/airmf-resources/airmf/3-sec-characteristics/) calls for representative evaluation, separate error measures, and external validity; its [MEASURE 2.5–2.7 guidance](https://airc.nist.gov/airmf-resources/playbook/measure/) supports uncertainty reporting and evaluation under stress. Repeated seeds quantify one source of variation; correlated windows do not become independent trials.

The next evidence gates are the fixed model comparison, independent capture evaluation, and isolated monitor regression, fault, and overload verification. ROAD adds useful normal activities and attack varieties, but its [creator record](https://zenodo.org/records/10462796) describes one vehicle. Vehicle or fleet deployment requires additional system-specific evidence and an independent safety/security review.
