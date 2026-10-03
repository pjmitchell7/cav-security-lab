# HCRL challenge recording qualification decision

Review date: 2026-09-30. Metadata verification timestamp: 2026-09-30 22:41:04 UTC. Source project HEAD: `6431985eb43f03727ae0ca7bfe8df2c85b8c4693`, with existing uncommitted work. This is a source qualification review, not a detector result.

## Decision and reason

**Insufficient evidence for the planned independent recording experiment.** The reviewed release metadata does not establish the separate clean acquisition groups, physical vehicle mapping, and matched clean/attack collection conditions required by the [research plan](CAN_FRESH_EVALUATION_PLAN.md).

The collection may support a later exploratory comparison after acquisition and use-term checks. This review does not find that its recordings are defective or that suitable sessions do not exist. It establishes that the accessible evidence does not qualify them for the declared question. No capture files were acquired, parsed, fitted, or scored; no detector experiment or tests were run.

## Source observations

The [collector page](https://ocslab.hksecurity.net/Datasets/carchallenge2020) identifies Hyundai Avante CN7 traffic, preliminary training/test material and a final host attack session. It distinguishes driving and stationary preliminary traffic and stationary final traffic. These are conditions and competition partitions, not verified independent acquisition sessions.

The [primary paper](https://www.ndss-symposium.org/wp-content/uploads/autosec2021_23035_paper.pdf), sections III and IV, identifies C-CAN. Section IV-D, pages 4–5, describes two testbed cars and roadway recordings available to participants on request. It does not map each released capture to an individual car or establish that those requested recordings are in the public archive. Section IV-A, page 3, describes original unlabeled submission fields; the current release advertises Class and SubClass labels. Check the acquired release rather than assuming the original competition schema.

Direct browser inspection of [the IEEE release page](https://ieee-dataport.org/open-access/car-hacking-attack-defense-challenge-2020-dataset) succeeded after the web reader's robots restriction. The page advertises `Car_Hacking_Challenge_Dataset_rev20Mar2021.zip`, 77.35 MB, and a page update of February 18, 2026. These are publisher metadata, not verified archive bytes or an acquisition date. It requires login for file access; the current browser session was not logged in. No account creation or sign-in was attempted.

| Publisher partition | Advertised normal rows | Advertised attack rows | Advertised total rows |
| --- | ---: | ---: | ---: |
| Preliminary training | 3,372,743 | 299,408 | 3,672,151 |
| Preliminary submission | 3,358,210 | 393,836 | 3,752,046 |
| Final submission | 1,090,312 | 179,998 | 1,270,310 |

These counts describe mixed traffic in advertised partitions. They are not locally verified frame counts or counts of standalone clean sessions. The release page advertises labeled CSV fields. Its public comments contain an author reply confirming login access, but the reviewed comments do not resolve the session or vehicle mapping. No explicit dataset license was identified in the reviewed descriptions; free research access does not establish redistribution terms.

## Qualification against the planned scope

| Required evidence | Review result |
| --- | --- |
| Same physical vehicle and bus across assigned captures | Model and C-CAN are described; physical vehicle alias per released file remains unknown. |
| Separate standalone clean fit and calibration groups | Not established by accessible metadata. Normal rows within mixed attack traffic are not standalone clean sessions. |
| At least two independent clean evaluation sessions | Session boundaries, duration, continuity, and released availability remain unverified. |
| At least two independent attack acquisition groups with matched clean controls | Competition sessions are described, but released group identity and corresponding clean controls are not established. |
| Target IDs and event annotations sufficient for the attribution criterion | Some attacks and IDs are described in the paper; a complete release-level event/target mapping is unverified. |
| Archive schema, chronology, duplicates and derivative lineage | Archive contents were not accessed. These checks were stopped after the essential provenance gap was established. |
| Permitted use and redistribution | Free access is advertised; exact release terms remain unverified. |

Unknowns remain unknown. Filename suffixes, model names, competition train/test assignments, and distinct timestamps cannot supply the missing provenance.

## Review boundary and next action

Completed one pass through collector metadata, the paper, and the publisher's visible release/file listing, plus one focused follow-up through public release comments for collection-history clarification. The internal archive/README was unavailable without login. The intake stopped before importer development or exhaustive overlap work, as required by the plan. A separate reviewer checked the primary paper and collector descriptions; this was an informed read-only review, not blind validation.

The owner confirmed that no recordings are currently available and requested a draft for the advisor. The next action is the [recording request](ASSISTANT_HANDOFF.md#recording-access-and-week-long-gap). Archive access may resolve some unknowns if a README or manifest documents vehicle and session identity; labels and timestamps alone would not establish the required provenance. New source searches, synthetic development studies, and changes to the detector require their own recorded decisions. The existing results and model artifacts remain preserved.

The machine-readable decision is saved locally under `runs/reports/hcrl-challenge-intake-20260930/decision.json`. It is a metadata decision record, not the generic inventory checker's output or a successful readiness gate. No training or scoring job is queued.


## Continuation note, 2026-10-03

This document records its original dated decision or implementation state. The [assistant handoff](ASSISTANT_HANDOFF.md) reconciles the current status: supervised timing integration and the additive attack-bearing engineering check are complete; independent recording qualification remains open. The owner manages advisor correspondence. The omitted email draft is personal correspondence, not a published protocol.
