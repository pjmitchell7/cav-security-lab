# CAN recording request for the next research experiment

Prepared 2026-09-30 for Professor Liu. Draft only. The request asks about existing authorized recordings and their collection information. It has not been sent.

## Email draft

Subject: CAN recordings for the next stage of my research

Hello Professor Liu,

Following the CARLA setup, I have been focusing on the CAN intrusion detection side of the project using recorded public datasets. The comparisons showed that detection performance can change substantially between vehicles and recording conditions, so I want to evaluate a narrower question before making further model changes.

My next goal is to learn normal message behavior from one vehicle and test whether unexpected extra messages can be detected in separate recordings from that same vehicle, while measuring false alarms and missed attacks. The main gap is access to recordings with enough collection history to distinguish separate sessions from excerpts of the same recording.

Does the lab have access to existing CAN logs from a vehicle or an authorized CAN testbench, or a collaborator who could provide them? Ideally, I would need several separate normal recordings from the same vehicle and bus, along with annotated attack recordings and clean recordings collected under comparable operating conditions. Notes identifying the recording sessions, bus, attack targets, and whether attacks were performed on the testbed or generated through replay would help establish what the data can support.

At this stage, I am asking about existing data and its documentation. Normal recordings alone could help evaluate false-alarm stability, although they would not establish attack detection. I would appreciate your guidance on what is available or whom I should contact.

Best,
Paul

The [recording intake packet](CAN_RECORDING_INTAKE.md) provides fillable collection notes and a neutral inventory starter. A file list and partial answers are enough to begin the review.

## Recording information if data is available

The [source qualification decision](CAN_HCRL_INTAKE_DECISION.md) explains the current evidence gap. The intended experiment is offline and passive. CARLA trajectories do not substitute for CAN bus recordings, and no GPU or new hardware is needed to review an existing collection.

| Information | Why it matters |
| --- | --- |
| Stable anonymous alias for the physical vehicle and bus/channel | Keeps enrollment and evaluation on the same system. A VIN or precise route is unnecessary. |
| Session/group identity, acquisition dates or documented chronology, and parent/excerpt relationships | Prevents treating chunks from one drive as independent confirmation. Several files from one trip remain one group. |
| Clean fit, calibration, and evaluation sessions | The proposed design starts with four separate clean groups: one fit, one calibration, and at least two evaluation groups. More files do not establish more independent sessions. |
| Attack groups and corresponding clean conditions | The planned mechanism comparison needs at least two independent annotated groups with matched operating context. Record which attacks were live on an isolated testbed, replayed, or synthetically edited. |
| Timestamp units, logger, resets/gaps and ordering notes; CAN IDs, DLC and payload | Supports faithful parsing and timing analysis. Report actual duration rather than inferring it from frame counts. |
| Row/event labels, target IDs and annotation method | Supports attack attribution, event timing, and a denominator that includes misses. |
| Sharing/use terms, release identity and previous reuse | Establishes authorized use and separates fresh confirmation from previously inspected evidence. |

Send a file list and available collection notes first. Missing information can be reported explicitly. No new attack campaign or on-road injection is requested. A clean-only collection can support an alert-stability study with an appropriately narrower claim.
